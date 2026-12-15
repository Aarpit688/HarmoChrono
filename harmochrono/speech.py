"""Speech-only model selection for mono transport adapters."""

from .runtime import VoiceIsolator
from .voice_lock import VoiceLock


def load_speech_model(model_id, *, onnx_path=None, reference=None, mode="keep", encoder_path=None, **kwargs):
    lock = model_id == "tse_16k"
    if lock and mode != "neutral" and reference is None:
        raise ValueError("Voice Lock keep/mute requires a speaker reference")
    if not lock and (reference is not None or mode != "keep" or encoder_path is not None):
        raise ValueError("Use model tse_16k for speaker selection")
    api = VoiceLock if lock else VoiceIsolator
    if onnx_path is not None:
        kwargs.pop("variant", None)
        if lock:
            kwargs["encoder_path"] = encoder_path
        model = api.from_onnx(onnx_path, **kwargs)
    else:
        model = api.from_pretrained(model_id=model_id, **kwargs)
    if model.is_block_mode:
        raise ValueError("Live streaming requires a 1-frame (10 ms) graph")
    if lock:
        model.set_mode(mode)
        if reference is not None:
            model.enroll(reference)
    return model
