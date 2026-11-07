"""Placements of LiveKit rooms on the LiveKit clusters.

A placement records the LiveKit cluster a LiveKit room lives on, from the first
credentials handed out for it until the LiveKit room finishes. Only rooms whose
lifecycle Django follows are placed: unregistered rooms never are, and live on
the default cluster.
"""

from logging import getLogger

from django.conf import settings
from django.utils import timezone

import aiohttp
from asgiref.sync import async_to_sync
from livekit.api import CreateRoomRequest, TwirpError  # pylint: disable=E0611

from core import utils
from core.models import Placement, Room

from .clusters import LiveKitClusterConfig, get_livekit_clusters
from .exceptions import (
    LiveKitRoomCreationError,
    NoCandidateLiveKitClusterError,
    PlacementChangedError,
)
from .strategies import PlacementContext, get_placement_strategy

logger = getLogger(__name__)

PLACEMENT_CREATION_ATTEMPTS = 3
PLACEMENT_UPDATE_ATTEMPTS = 2


def _insert_placement(new_placement: Placement) -> Placement | None:
    """Insert a placement, unless its LiveKit room is placed already, and
    return the LiveKit room's placement read back.

    bulk_create(ignore_conflicts=True) does not tell whether it inserted the
    placement: the one read back is the new placement only if it has its id.
    When another request placed the LiveKit room meanwhile and its placement is
    gone by the time it is read back, the insertion is tried again, a bounded
    number of times, after which None is returned.
    """
    for _attempt in range(PLACEMENT_CREATION_ATTEMPTS):
        Placement.objects.bulk_create([new_placement], ignore_conflicts=True)
        placement = Placement.objects.filter(room_name=new_placement.room_name).first()
        if placement is not None:
            return placement
    return None


class PlacementService:
    """Service for the placements of LiveKit rooms on LiveKit clusters."""

    @classmethod
    def cluster_for(cls, room_name: str) -> LiveKitClusterConfig:
        """Return the LiveKit cluster on which a LiveKit room is managed.

        With a single registered cluster, every room lives there, and the
        database is not queried. Otherwise it is the cluster of the room's
        placement, as long as that cluster is registered. Rooms without
        placement, either unregistered, live since before placements existed or
        not placed yet, and rooms placed on a cluster since removed from the
        registry, are managed on the default cluster.
        """
        clusters = get_livekit_clusters()
        default_cluster = clusters[0]
        if len(clusters) == 1:
            return default_cluster

        placed_on = (
            Placement.objects.filter(room_name=room_name)
            .values_list("cluster", flat=True)
            .first()
        )
        if placed_on is None:
            return default_cluster

        for cluster in clusters:
            if cluster.name == placed_on:
                return cluster

        logger.warning(
            "LiveKit room %s is placed on LiveKit cluster %s, which is not "
            "registered: managing it on the default cluster %s",
            room_name,
            placed_on,
            default_cluster.name,
        )
        return default_cluster

    @classmethod
    def candidates(cls) -> tuple[LiveKitClusterConfig, ...]:
        """Return the LiveKit clusters that may receive new placements.

        They are the registered clusters, in registry order, but for those
        weighing 0, which keep their live rooms and receive no new placement.
        """
        return tuple(
            cluster for cluster in get_livekit_clusters() if cluster.weight > 0
        )

    @classmethod
    def choose_cluster(
        cls, room_name: str, room: Room | None = None
    ) -> LiveKitClusterConfig:
        """Return the LiveKit cluster on which to place a LiveKit room.

        The placement strategy named by LIVEKIT_PLACEMENT_STRATEGY picks it
        among the candidates, knowing the LiveKit room's name and the room it is
        named after, if any. Without any candidate, no LiveKit room can be
        placed anywhere: this is logged as critical and raises
        NoCandidateLiveKitClusterError.
        """
        candidates = cls.candidates()
        if not candidates:
            logger.critical(
                "No LiveKit cluster may receive new placements: LiveKit room %s "
                "cannot be placed",
                room_name,
            )
            raise NoCandidateLiveKitClusterError(
                "No LiveKit cluster may receive new placements."
            )
        context = PlacementContext(room_name=room_name, room=room)
        return get_placement_strategy().choose(candidates, context)

    @classmethod
    def place(cls, room_name: str, room: Room | None = None) -> LiveKitClusterConfig:
        """Make a LiveKit room ready to be joined and return its LiveKit cluster.

        It is called each time credentials are handed out for the LiveKit room,
        which must be for the cluster returned. A LiveKit room without placement
        is placed on the cluster the placement strategy picks, knowing the room
        it is named after, if any. A placement on a cluster no longer registered
        is deleted, and the LiveKit room placed again.

        LiveKit clusters need not create rooms on their own, so the LiveKit room
        is then created on its cluster, unless it is live there already, and
        its SID recorded on its placement, which is no longer absent from its
        cluster. That is done only as long as the placement is still the one
        read, with the same epoch, and with the SID read or the very SID the
        cluster just returned, which another request creating the LiveKit room
        at the same time records too. Otherwise, as when it was relocated or
        deleted meanwhile, or got another SID, the placement is read again and
        the LiveKit room created once more.

        Raise LiveKitRoomUnavailableError, which means trying again later:
        NoCandidateLiveKitClusterError when no cluster may receive the LiveKit
        room, LiveKitRoomCreationError when its cluster fails to create it, and
        PlacementChangedError when its placement keeps changing. A placement
        created by this call is deleted when its LiveKit room cannot be created,
        since no one was handed out credentials for it, so that the next call
        may place the LiveKit room elsewhere. An older placement stays.
        """
        for _attempt in range(PLACEMENT_UPDATE_ATTEMPTS):
            placement, cluster, created = cls._get_or_create_placement(room_name, room)
            try:
                sid = cls.create_livekit_room(room_name, cluster)
            except LiveKitRoomCreationError:
                if created:
                    cls._delete_created_placement(placement, cluster)
                raise

            if Placement.objects.filter(
                pk=placement.pk, epoch=placement.epoch, sid__in=(placement.sid, sid)
            ).update(sid=sid, absent_since=None, updated_at=timezone.now()):
                return cluster

            logger.info(
                "Placement of LiveKit room %s changed while LiveKit cluster %s "
                "created it: reading it again",
                room_name,
                cluster.name,
            )

        logger.warning(
            "Placement of LiveKit room %s kept changing while its LiveKit room "
            "was created",
            room_name,
        )
        raise PlacementChangedError(
            f"The placement of LiveKit room {room_name} kept changing."
        )

    @classmethod
    def _get_or_create_placement(
        cls, room_name: str, room: Room | None
    ) -> tuple[Placement, LiveKitClusterConfig, bool]:
        """Return the placement of a LiveKit room, placing it if need be.

        Return the placement, its registered LiveKit cluster and whether this
        call created the placement. Another request may place the LiveKit room
        at the same time: both then get the one placement read back. A
        placement on a cluster no longer registered is deleted, provided it did
        not change meanwhile, and the LiveKit room placed again, a bounded
        number of times.
        """
        clusters = {cluster.name: cluster for cluster in get_livekit_clusters()}
        for _attempt in range(PLACEMENT_CREATION_ATTEMPTS):
            created = False
            placement = Placement.objects.filter(room_name=room_name).first()
            if placement is None:
                new_placement = Placement(
                    room_name=room_name,
                    room=room,
                    cluster=cls.choose_cluster(room_name, room).name,
                )
                placement = _insert_placement(new_placement)
                if placement is None:
                    break
                created = placement.pk == new_placement.pk
                if created:
                    logger.info(
                        "Placed LiveKit room %s on LiveKit cluster %s",
                        room_name,
                        placement.cluster,
                    )

            cluster = clusters.get(placement.cluster)
            if cluster is not None:
                return placement, cluster, created

            logger.warning(
                "LiveKit room %s is placed on LiveKit cluster %s, which is not "
                "registered: placing it again",
                room_name,
                placement.cluster,
            )
            Placement.objects.filter(
                pk=placement.pk, epoch=placement.epoch, cluster=placement.cluster
            ).delete()

        raise PlacementChangedError(
            f"The placement of LiveKit room {room_name} kept changing."
        )

    @staticmethod
    def _delete_created_placement(placement: Placement, cluster: LiveKitClusterConfig):
        """Delete a placement whose LiveKit room its cluster failed to create.

        It is deleted only while it still has the epoch read and no SID: no one
        was handed out credentials for it then.
        """
        deleted, _ = Placement.objects.filter(
            pk=placement.pk, epoch=placement.epoch, sid=""
        ).delete()
        if deleted:
            logger.info(
                "Deleted the placement of LiveKit room %s on LiveKit cluster %s, "
                "which failed to create it",
                placement.room_name,
                cluster.name,
            )

    @classmethod
    def create_livekit_room(cls, room_name: str, cluster: LiveKitClusterConfig) -> str:
        """Create a LiveKit room on a LiveKit cluster and return its SID.

        A LiveKit room live there already is kept as it is, and its SID
        returned. No metadata is sent: the cluster would store it in place of
        a live LiveKit room's, but leave the live room with its own. The
        cluster is given LIVEKIT_CREATE_ROOM_TIMEOUT_SECONDS to answer.

        Raise LiveKitRoomCreationError when the cluster cannot be reached, does
        not answer in time or answers with an error.
        """
        return cls._create_livekit_room(room_name, cluster)

    @staticmethod
    @async_to_sync
    async def _create_livekit_room(
        room_name: str, cluster: LiveKitClusterConfig
    ) -> str:
        """Create a LiveKit room on a LiveKit cluster and return its SID."""
        lkapi = utils.create_livekit_client(
            cluster=cluster, timeout=settings.LIVEKIT_CREATE_ROOM_TIMEOUT_SECONDS
        )
        try:
            livekit_room = await lkapi.room.create_room(
                CreateRoomRequest(name=room_name)
            )
        except (TwirpError, TimeoutError, aiohttp.ClientError) as error:
            logger.exception(
                "LiveKit cluster %s failed to create LiveKit room %s",
                cluster.name,
                room_name,
            )
            raise LiveKitRoomCreationError(
                f"LiveKit cluster {cluster.name} failed to create LiveKit room "
                f"{room_name}."
            ) from error
        finally:
            await lkapi.aclose()
        return livekit_room.sid
