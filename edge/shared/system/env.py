"""
Environment configuration for Smart Buffet CV.

Loads variables from .env file and provides typed access via the `env` singleton.
All environment variables should be accessed through this module.
"""
import os
import re
from pathlib import Path


def _load_dotenv():
    """Load variables from .env if it exists (no external dependencies)."""
    env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
    if not env_path.exists():
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if value and value[0] in ('"', "'") and value[-1] == value[0]:
                    value = value[1:-1]
                if key and key not in os.environ:
                    os.environ[key] = value


_load_dotenv()


class Env:
    """
    Typed access to environment variables.

    Usage:
        from shared.system.env import env
        print(env.LOG_LEVEL)
    """

    # =========================================================================
    # INFRASTRUCTURE
    # =========================================================================

    @property
    def BACKEND_BASE_URL(self):
        """Backend API base URL."""
        return os.getenv("BACKEND_BASE_URL", "http://localhost:8000/api/")

    @property
    def CV_API_KEY(self):
        """API key for CV authentication."""
        return os.getenv("CV_API_KEY", "")

    # =========================================================================
    # TURNS / GATING
    # =========================================================================

    @property
    def RESTAURANT_TURN_GATING(self):
        """Apagar las camaras de pase del restaurante fuera del turno de servicio.

        El pase del restaurante no tiene bascula, asi que sin este gating la
        camara captura durante la preparacion y la limpieza y llena la cola de
        "Identificar platos". Escape hatch por si en un local concreto recorta
        capturas legitimas.
        """
        return os.getenv("RESTAURANT_TURN_GATING", "true").lower() == "true"

    # =========================================================================
    # PROCESSING
    # =========================================================================

    @property
    def NUM_WORKERS(self):
        """Number of worker processes for camera processing."""
        return int(os.getenv("NUM_WORKERS", "3"))

    # =========================================================================
    # DEBUG / LOGGING
    # =========================================================================

    @property
    def LOG_LEVEL(self):
        """Logging level: DEBUG, INFO, WARNING, ERROR."""
        return os.environ.get("LOG_LEVEL", "DEBUG")

    @property
    def LOG_LEVEL_OVERRIDES(self):
        """Comma-separated 'logger:LEVEL' pairs applied after defaults.

        Example: 'mbo.usecase.consumption:DEBUG,mbo.tracking:DEBUG'
        Lights up a single subtree without flipping the global LOG_LEVEL.
        """
        return os.environ.get("LOG_LEVEL_OVERRIDES", "")

    @property
    def LOG_FORMAT(self):
        """Console formatter: 'compact' (single-line) or 'json' (one JSON per record)."""
        return os.environ.get("LOG_FORMAT", "compact")

    @property
    def LOG_DISABLE_THIRD_PARTY(self):
        """Pin urllib3/requests/PIL/matplotlib/Gst/asyncio to WARNING."""
        return os.environ.get("LOG_DISABLE_THIRD_PARTY", "true").lower() == "true"

    @property
    def DEBUG_SHOW(self):
        """Enable debug mode: OpenCV visualization + IoT logging (Foxglove WebSocket)."""
        return os.getenv("DEBUG_SHOW", "False").lower() == "true"

    @property
    def SHOW_INFERENCE_TIME(self):
        """Log YOLO inference time."""
        return os.getenv("SHOW_INFERENCE_TIME", "False").lower() == "true"

    # =========================================================================
    # TRACKING - TRAY (AnchorTracker)
    # =========================================================================

    @property
    def TRAY_TRACK_ACTIVATION_THRESHOLD(self):
        """Minimum confidence to activate tray tracking."""
        return float(os.getenv("TRAY_TRACK_ACTIVATION_THRESHOLD", "0.40"))

    @property
    def TRAY_REFRESH_FRAMES(self):
        """Frames between tray embedding refreshes (~2min at 25fps)."""
        return int(os.getenv("TRAY_REFRESH_FRAMES", "3000"))

    @property
    def TRAY_REID_MAX_DISTANCE_RATIO(self):
        """Max distance ratio (center-to-center / bbox diagonal) for re-ID."""
        return float(os.getenv("TRAY_REID_MAX_DISTANCE_RATIO", "1.5"))

    @property
    def TRAY_HISTORY_REID_MAX_FRAMES(self):
        """Max frames since disappearance to search in history (~10min at 30fps)."""
        return int(os.getenv("TRAY_HISTORY_REID_MAX_FRAMES", "18000"))

    @property
    def TRAY_DRIFT_THRESHOLD_RATIO(self):
        """Center-to-center / diagonal ratio to consider 'movement'."""
        return float(os.getenv("TRAY_DRIFT_THRESHOLD_RATIO", "0.15"))

    @property
    def TRAY_HOME_STABILITY_FRAMES(self):
        """Consecutive quiet frames to update home_bbox (~2s at 25fps)."""
        return int(os.getenv("TRAY_HOME_STABILITY_FRAMES", "50"))

    # =========================================================================
    # TRACKING - TOUCH (ByteTrack for hands)
    # =========================================================================

    @property
    def TOUCH_TRACK_ACTIVATION_THRESHOLD(self):
        return float(os.getenv("TOUCH_TRACK_ACTIVATION_THRESHOLD", "0.15"))

    @property
    def TOUCH_LOST_TRACK_BUFFER(self):
        return int(os.getenv("TOUCH_LOST_TRACK_BUFFER", "30"))

    @property
    def TOUCH_MINIMUM_MATCHING_THRESHOLD(self):
        """IoU threshold - low because hands move fast between frames."""
        return float(os.getenv("TOUCH_MINIMUM_MATCHING_THRESHOLD", "0.1"))

    @property
    def TOUCH_MINIMUM_CONSECUTIVE_FRAMES(self):
        return int(os.getenv("TOUCH_MINIMUM_CONSECUTIVE_FRAMES", "1"))

    # =========================================================================
    # TRACKING - OTHER (ByteTrack for objects: spoon, tong, dish)
    # =========================================================================

    @property
    def OTHER_TRACK_ACTIVATION_THRESHOLD(self):
        return float(os.getenv("OTHER_TRACK_ACTIVATION_THRESHOLD", "0.2"))

    @property
    def OTHER_LOST_TRACK_BUFFER(self):
        return int(os.getenv("OTHER_LOST_TRACK_BUFFER", "100"))

    @property
    def OTHER_MINIMUM_MATCHING_THRESHOLD(self):
        return float(os.getenv("OTHER_MINIMUM_MATCHING_THRESHOLD", "0.65"))

    @property
    def OTHER_MINIMUM_CONSECUTIVE_FRAMES(self):
        return int(os.getenv("OTHER_MINIMUM_CONSECUTIVE_FRAMES", "1"))

    # =========================================================================
    # TRACKING - GRAB (bottle, item)
    # =========================================================================

    @property
    def GRAB_TRACK_ACTIVATION_THRESHOLD(self):
        return float(os.getenv("GRAB_TRACK_ACTIVATION_THRESHOLD", "0.3"))

    # =========================================================================
    # ANCHOR TRACKER (advanced configuration)
    # =========================================================================

    @property
    def ANCHOR_SPATIAL_WEIGHT(self):
        """Spatial score weight in combined matching (spatial + appearance)."""
        return float(os.getenv("ANCHOR_SPATIAL_WEIGHT", "0.4"))

    @property
    def ANCHOR_APPEARANCE_WEIGHT(self):
        """Embedding cosine similarity weight in combined matching."""
        return float(os.getenv("ANCHOR_APPEARANCE_WEIGHT", "0.6"))

    @property
    def ANCHOR_MATCH_THRESHOLD(self):
        """Minimum threshold to accept a combined match."""
        return float(os.getenv("ANCHOR_MATCH_THRESHOLD", "0.4"))

    @property
    def ANCHOR_CONFIRMATION_MIN_HITS(self):
        """Minimum hits within window to confirm a TENTATIVE anchor."""
        return int(os.getenv("ANCHOR_CONFIRMATION_MIN_HITS", "50"))

    @property
    def ANCHOR_CONFIRMATION_WINDOW(self):
        """Frame window for hit accumulation."""
        return int(os.getenv("ANCHOR_CONFIRMATION_WINDOW", "100"))

    @property
    def ANCHOR_DORMANT_WINDOW(self):
        """Consecutive frames without YOLO detection to transition to DORMANT."""
        return int(os.getenv("ANCHOR_DORMANT_WINDOW", "10"))

    @property
    def ANCHOR_EMBEDDING_REFRESH_INTERVAL(self):
        """Frames between periodic embedding refreshes in tracker."""
        return int(os.getenv("ANCHOR_EMBEDDING_REFRESH_INTERVAL", "500"))

    @property
    def ANCHOR_BBOX_SMOOTHING_ALPHA(self):
        """EMA alpha for bbox smoothing (0.0=max smooth, 1.0=no smooth)."""
        return float(os.getenv("ANCHOR_BBOX_SMOOTHING_ALPHA", "0.6"))

    @property
    def ANCHOR_EMBEDDING_EMA_ALPHA(self):
        """EMA alpha for embeddings (0.2 = 20% new + 80% history)."""
        return float(os.getenv("ANCHOR_EMBEDDING_EMA_ALPHA", "0.2"))

    @property
    def ANCHOR_MAX_BBOX_DRIFT_RATIO(self):
        """Max allowed drift from home_bbox (in diagonals). 0 disables."""
        return float(os.getenv("ANCHOR_MAX_BBOX_DRIFT_RATIO", "0.4"))

    @property
    def DORMANT_MAX_DISTANCE_RATIO(self):
        """Max distance ratio to reactivate DORMANT anchor. 0 disables."""
        return float(os.getenv("DORMANT_MAX_DISTANCE_RATIO", "0.5"))

    @property
    def REPLACEMENT_SIMILARITY_THRESHOLD(self):
        """Similarity threshold for REPLACEMENT detection on reactivation."""
        return float(os.getenv("REPLACEMENT_SIMILARITY_THRESHOLD", "0.85"))

    @property
    def REPLACEMENT_MAX_REACTIVATION_FRAMES(self):
        """Max absence frames to consider same tray (~60s at 25fps). 0 disables."""
        return int(os.getenv("REPLACEMENT_MAX_REACTIVATION_FRAMES", "1500"))

    @property
    def ANCHOR_PURE_APPEARANCE_THRESHOLD(self):
        """Similarity threshold to reactivate DORMANT by appearance only (no spatial)."""
        return float(os.getenv("ANCHOR_PURE_APPEARANCE_THRESHOLD", "0.85"))

    @property
    def TRACK_DEDUP_IOU_THRESHOLD(self):
        """Min IoU to consider two tracks as duplicates (0-1)."""
        return float(os.getenv("TRACK_DEDUP_IOU_THRESHOLD", "0.7"))

    # =========================================================================
    # PENDING IDENTIFICATION
    # =========================================================================

    @property
    def PENDING_RETRY_INTERVAL(self):
        """Frames between DORMANT identification retries (~5s at 25fps)."""
        return int(os.getenv("PENDING_RETRY_INTERVAL", "125"))

    @property
    def PENDING_MAX_RETRIES(self):
        """Max retries before creating new anchor."""
        return int(os.getenv("PENDING_MAX_RETRIES", "2"))

    @property
    def PENDING_MAX_MISSING_FRAMES(self):
        """Frames without seeing before discarding pending (~1s at 25fps)."""
        return int(os.getenv("PENDING_MAX_MISSING_FRAMES", "30"))

    @property
    def PENDING_POSITION_THRESHOLD(self):
        """Max drift (in diagonals) to consider same detection in pending."""
        return float(os.getenv("PENDING_POSITION_THRESHOLD", "0.5"))

    # =========================================================================
    # ITEM GROUP
    # =========================================================================

    @property
    def ITEM_GROUP_MIN_ITEMS(self):
        """Minimum items for a valid group."""
        return int(os.getenv("ITEM_GROUP_MIN_ITEMS", "3"))

    @property
    def ITEM_GROUP_DISTANCE(self):
        """Max distance between items to group them (pixels at fullres)."""
        return int(os.getenv("ITEM_GROUP_DISTANCE", "200"))

    @property
    def ITEM_GROUP_SIMILARITY_THRESHOLD(self):
        """Min cosine similarity between embeddings to group items (0-1)."""
        return float(os.getenv("ITEM_GROUP_SIMILARITY_THRESHOLD", "0.75"))

    @property
    def ITEM_GROUP_HAND_OVERLAP_MIN(self):
        """Min overlap ratio (intersection / touch area) to consider hand over group."""
        return float(os.getenv("ITEM_GROUP_HAND_OVERLAP_MIN", "0.15"))

    @property
    def ITEM_GROUP_STABILIZATION_FRAMES(self):
        """Frames to wait after hand exit for item_count stabilization."""
        return int(os.getenv("ITEM_GROUP_STABILIZATION_FRAMES", "15"))

    @property
    def ITEM_GROUP_MIN_INTERACTION_FRAMES(self):
        """Min interaction frames for valid consumption."""
        return int(os.getenv("ITEM_GROUP_MIN_INTERACTION_FRAMES", "3"))

    @property
    def ITEM_GROUP_CONSUMPTION_COOLDOWN(self):
        """Cooldown frames per group after emitting event (~2s at 25fps)."""
        return int(os.getenv("ITEM_GROUP_CONSUMPTION_COOLDOWN", "50"))

    # =========================================================================
    # PASSOUT (Mesa de pase / Kitchen pass station — Listen Period machine)
    # =========================================================================

    @property
    def PASSOUT_MIN_WEIGHT_GRAMS(self):
        """Peso mínimo (g) para considerar que hay una bandeja sobre la báscula
        y arrancar/sostener un Listen Period por la vía del stream SIRU.

        Subido a 150g (iter1) para evitar trays-fantasma por rebotes
        post-impresión: cuando la báscula imprime el ticket, el peso oscila
        entre 0 y ~100g durante 100-300ms; con MIN=20g esos rebotes abrían
        trays que morían sin frames acumulados → drops de KITCHEN_OUT cuando
        el PRINT real caía sobre esa tray fantasma. Una bandeja de pase real
        pesa ≥ 200g."""
        return float(os.getenv("PASSOUT_MIN_WEIGHT_GRAMS", "150.0"))

    @property
    def PASSOUT_SCALE_ZONE_SIDE_PCT(self):
        """Lado del cuadrado central que define la zona de la báscula, como
        fracción del ancho del frame. Centrado vertical y horizontalmente.
        Una detección de tray cuenta como `tray_in_zone` si su centro cae aquí."""
        return float(os.getenv("PASSOUT_SCALE_ZONE_SIDE_PCT", "0.5"))

    @property
    def PASSOUT_WEIGHT_DROP_HYSTERESIS_S(self):
        """Segundos consecutivos con peso < MIN para considerar la bandeja
        retirada y cerrar la bandeja activa (pasa a estado pending). Cubre
        auto-tares y micro-jitter del SIRU (típico 200-500ms) sin abrir
        falsos cierres en mitad de una bandeja apoyada. Default 0.8s."""
        return float(os.getenv("PASSOUT_WEIGHT_DROP_HYSTERESIS_S", "0.8"))

    @property
    def PASSOUT_LATE_PRINT_GRACE_S(self):
        """Ventana tras cierre por weight-drop esperando un PRINT tardío que
        convierta la bandeja a KITCHEN_OUT. Si vence sin PRINT, se emite
        KITCHEN_IN con la moda de peso.

        Subido a 3.0s (iter1) para tolerar el jitter del replay MCAP y la
        pausa que la báscula hace al imprimir el ticket (~1s sostenida que
        cuenta como weight-drop, seguida del PRINT). Con 2.0s, PRINTs que
        llegaban 17ms tarde caían en `on_print_block` sin pending viva y
        atropellaban tray-fantasma → IN incorrecto + OUT drop."""
        return float(os.getenv("PASSOUT_LATE_PRINT_GRACE_S", "3.0"))

    @property
    def PASSOUT_PRINT_DEBOUNCE_S(self):
        """Mínimo entre PRINTs consecutivos para considerarlos eventos
        distintos. PRINTs separados por menos de esto son ruido firmware y
        se descartan (regla operativa: una bandeja física = un PRINT real).
        Default 0.3s — los PRINTs reales en operación están separados por
        segundos, así que 300ms basta para filtrar el doble-rebote de
        hardware sin perder eventos legítimos."""
        return float(os.getenv("PASSOUT_PRINT_DEBOUNCE_S", "0.3"))

    @property
    def PASSOUT_ORPHAN_PRINT_FRAME_AGE_S(self):
        """Edad máxima (segundos) de un frame en el buffer reciente para
        asociarlo a un PRINT huérfano (PRINT sin bandeja activa ni pending).
        Si no hay ningún frame reciente dentro de esta ventana, el PRINT
        huérfano se descarta — probablemente es ruido del firmware fuera de
        contexto. Default 5.0s."""
        return float(os.getenv("PASSOUT_ORPHAN_PRINT_FRAME_AGE_S", "5.0"))

    @property
    def PASSOUT_IOU_CLUSTER_THRESHOLD(self):
        """IoU mínimo para agrupar dos bboxes en el mismo cluster al elegir el
        frame representativo. Alto → solo bandeja realmente quieta agrupa."""
        return float(os.getenv("PASSOUT_IOU_CLUSTER_THRESHOLD", "0.7"))

    @property
    def PASSOUT_SETTLE_DELAY_S(self):
        """Segundos que espera el pase de restaurant (vision-only) entre que
        la bandeja se estabiliza en zona y el instante en que recorta el frame
        que viaja al backend.

        Sin este retardo el crop sale del momento en que la bandeja todavía se
        estaba posando: manos dentro del encuadre y motion blur. Como el
        embedding DINOv3 se calcula sobre esa misma imagen, la identificación
        del plato en Qdrant se degrada igual que la foto.

        Default 3.0s. Override por estación con
        `PASSOUT_SETTLE_DELAY_S_<STATION_ID>` — ver `passout_settle_delay_s`."""
        return max(0.0, float(os.getenv("PASSOUT_SETTLE_DELAY_S", "3.0")))

    def passout_settle_delay_s(self, station_id=None):
        """Settle delay efectivo de una estación de pase concreta.

        Busca primero `PASSOUT_SETTLE_DELAY_S_<STATION_ID>` (station_id en
        mayúsculas, todo lo no alfanumérico colapsado a '_') y cae al global
        `PASSOUT_SETTLE_DELAY_S` si no existe o no es un número.

        Ej.: estación "pase-cocina 1" → PASSOUT_SETTLE_DELAY_S_PASE_COCINA_1=1.5
        Se cambia en el .env del edge y se reinicia el contenedor; no toca código."""
        if station_id:
            suffix = re.sub(r"[^A-Za-z0-9]+", "_", str(station_id)).strip("_").upper()
            if suffix:
                raw = os.getenv(f"PASSOUT_SETTLE_DELAY_S_{suffix}")
                if raw is not None:
                    try:
                        return max(0.0, float(raw))
                    except ValueError:
                        pass  # valor basura en .env → default global
        return self.PASSOUT_SETTLE_DELAY_S

    @property
    def PASSOUT_TARE_THRESHOLD_GRAMS(self):
        """Threshold for auto-tare (grams). Used by scale_worker, not by use_case."""
        return float(os.getenv("PASSOUT_TARE_THRESHOLD_GRAMS", "3.0"))

    @property
    def PASSOUT_SCALE_RECONNECT_INTERVAL_S(self):
        """Segundos entre reconexiones forzadas del PassoutScaleWorker. La báscula
        Mettler-Toledo/Kern desincroniza internamente el routing de bloques PRINT
        al socket TCP si la conexión permanece abierta demasiado tiempo. Cerrar
        y reabrir cada N segundos fuerza al firmware a re-enganchar PRINT al
        socket vivo. 0 desactiva. Default 60.0 (mismo patrón que waste scale)."""
        return float(os.getenv("PASSOUT_SCALE_RECONNECT_INTERVAL_S", "60.0"))

    @property
    def PASSOUT_INVERT_IN_OUT(self):
        """TEMPORAL — invierte la semántica IN/OUT del passout para debug.
        False (default): semántica operativa correcta — PRINT pulsado → OUT,
        sin PRINT → IN. True: invertido (PRINT → IN, sin PRINT → OUT).
        Existe para validar flujo de eventos al backend cuando un tipo está
        siendo rechazado por matcher kitchen-side. Set PASSOUT_INVERT_IN_OUT=true
        en .env y reinicia el contenedor para activar."""
        return os.getenv("PASSOUT_INVERT_IN_OUT", "false").lower() in ("1", "true", "yes")

    @property
    def PASSOUT_TARE_COOLDOWN(self):
        """Minimum seconds between consecutive auto-tares."""
        return float(os.getenv("PASSOUT_TARE_COOLDOWN", "5.0"))

    @property
    def PASSOUT_TID_CHANGE_MIN_FRAMES(self):
        """Frames consecutivos con un tracker_id distinto del que abrió la
        ActiveTray para considerar que es una bandeja nueva (cambio en
        caliente sin que el peso baje < MIN). Si se cumple, la tray actual
        se cierra como KITCHEN_IN y se abre una nueva con la moda residual.

        Resuelve el patrón "operario apila/sustituye sin retirar": el peso
        nunca cae a 0, `last_above_min_ts` se refresca cada sample y la FSM
        actual no cierra → dos o más bandejas físicas se fusionan en un solo
        evento. ByteTrack ya asigna IDs estables y no reusados, así que el
        cambio sostenido es señal limpia.

        25 frames ≈ 0.83s a 30fps. Subido desde 12 (iter1→iter2) tras observar
        falsos positivos por flicker de ByteTrack post auto-tare: el tid de
        una bandeja física estable cambió 200→211 y los 12 frames se
        cumplieron en 0.4s, cerrando una tray viva sin razón."""
        return int(os.getenv("PASSOUT_TID_CHANGE_MIN_FRAMES", "25"))

    @property
    def PASSOUT_VISION_STABILITY_FRAMES(self):
        """Vision-only mode: frames consecutivos con tray en zona e IoU del bbox
        respecto al previo >= STABILITY_IOU para considerar la bandeja estabilizada
        y emitir KITCHEN_OUT. 20 frames ≈ 0.7s a 30fps."""
        return int(os.getenv("PASSOUT_VISION_STABILITY_FRAMES", "20"))

    @property
    def PASSOUT_VISION_STABILITY_IOU(self):
        """Vision-only mode: IoU mínimo entre el bbox actual y el del frame previo
        para considerar la bandeja inmóvil. Alto (0.85) → solo bandeja quieta de
        verdad. Si baja, el contador de estabilidad se resetea."""
        return float(os.getenv("PASSOUT_VISION_STABILITY_IOU", "0.85"))

    # =========================================================================
    # WEIGHING (Waste scales auto-tare)
    # =========================================================================

    @property
    def WEIGHING_TARE_THRESHOLD_GRAMS(self):
        """Threshold for auto-tare on weighing scales (grams). Tare if 0 < weight < threshold."""
        return float(os.getenv("WEIGHING_TARE_THRESHOLD_GRAMS", "5.0"))

    @property
    def WEIGHING_TARE_COOLDOWN(self):
        """Minimum seconds between consecutive auto-tares on weighing scales."""
        return float(os.getenv("WEIGHING_TARE_COOLDOWN", "5.0"))

    @property
    def WEIGHING_STUCK_TARE_S(self):
        """Segundos que un peso positivo estable (ya pesado) puede persistir antes
        de forzar un tare. Báscula de poner-pesar-retirar: si la carga sigue encima,
        el gate reabriría ventana cada WEIGHING_STREAM_MAX_EVENT_S y duplicaría el
        evento. Debe estar entre el tiempo de emisión del gate (~MIN_EVENT_MS) y
        MAX_EVENT_S para tarar ANTES de la reemisión. 0 → desactivado."""
        return float(os.getenv("WEIGHING_STUCK_TARE_S", "20.0"))

    @property
    def WEIGHING_STUCK_TARE_TOL_KG(self):
        """Tolerancia para considerar que el stream sigue en 'el mismo peso' pegado."""
        return float(os.getenv("WEIGHING_STUCK_TARE_TOL_KG", "0.3"))

    # =========================================================================
    # WEIGHING (Stream-gated waste events)
    # Detecta el fin de una pesada leyendo el stream SICS continuo, sin depender
    # de que el firmware envíe bloques PRINT (que en este despliegue no llegan).
    # =========================================================================

    @property
    def WEIGHING_STREAM_GATING_ENABLED(self):
        """Habilita el gate por stream. Off → sólo bloques PRINT dispararán evento."""
        return os.getenv("WEIGHING_STREAM_GATING_ENABLED", "true").lower() in ("1", "true", "yes")

    @property
    def WEIGHING_STREAM_START_KG(self):
        return float(os.getenv("WEIGHING_STREAM_START_KG", "0.10"))

    @property
    def WEIGHING_STREAM_START_HOLD_SAMPLES(self):
        return int(os.getenv("WEIGHING_STREAM_START_HOLD_SAMPLES", "2"))

    @property
    def WEIGHING_STREAM_END_KG(self):
        return float(os.getenv("WEIGHING_STREAM_END_KG", "0.05"))

    @property
    def WEIGHING_STREAM_END_HOLD_SAMPLES(self):
        return int(os.getenv("WEIGHING_STREAM_END_HOLD_SAMPLES", "4"))

    @property
    def WEIGHING_STREAM_END_CLOSE_S(self):
        """Cierre por tiempo: si pasa este intervalo sin peso > end_kg, cierra.
        Sirve cuando el stream rate cae (dedup del audit, network hiccup)."""
        return float(os.getenv("WEIGHING_STREAM_END_CLOSE_S", "2.0"))

    @property
    def WEIGHING_STREAM_MIN_EVENT_MS(self):
        return int(os.getenv("WEIGHING_STREAM_MIN_EVENT_MS", "2000"))

    @property
    def WEIGHING_STREAM_MIN_EVENT_SAMPLES(self):
        return int(os.getenv("WEIGHING_STREAM_MIN_EVENT_SAMPLES", "8"))

    @property
    def WEIGHING_STREAM_MAX_EVENT_S(self):
        return float(os.getenv("WEIGHING_STREAM_MAX_EVENT_S", "120.0"))

    @property
    def WEIGHING_STREAM_PLATEAU_TOL_KG(self):
        return float(os.getenv("WEIGHING_STREAM_PLATEAU_TOL_KG", "0.3"))

    @property
    def WEIGHING_STREAM_PLATEAU_WINDOW(self):
        return int(os.getenv("WEIGHING_STREAM_PLATEAU_WINDOW", "5"))

    @property
    def WEIGHING_STREAM_TRIM_MS(self):
        return int(os.getenv("WEIGHING_STREAM_TRIM_MS", "500"))

    @property
    def WEIGHING_STREAM_POST_EVENT_COOLDOWN_S(self):
        return float(os.getenv("WEIGHING_STREAM_POST_EVENT_COOLDOWN_S", "3.0"))

    @property
    def WEIGHING_STREAM_PRINT_DEDUP_S(self):
        """Si llega un PRINT real dentro de esta ventana tras un evento por stream,
        el PRINT gana. Y si acaba de llegar un PRINT, se ignora el evento stream que
        cierre en los próximos N segundos."""
        return float(os.getenv("WEIGHING_STREAM_PRINT_DEDUP_S", "10.0"))

    # =========================================================================
    # MEDIAMTX (RTSP Republishing)
    # =========================================================================

    @property
    def MEDIAMTX_PORT(self):
        """MediaMTX RTSP listening port."""
        return int(os.getenv("MEDIAMTX_PORT", "8554"))

    @property
    def IOT_LOG_PORT(self):
        """Foxglove WebSocket port for live IoT logging (recorder connects here)."""
        return int(os.getenv("IOT_LOG_PORT", "8765"))


# Singleton instance
env = Env()
