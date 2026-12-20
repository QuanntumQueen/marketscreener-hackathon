"""Второе мнение о состоянии свечи. Не меняет решение и не порождает сделку."""
from hashlib import sha256
import joblib
import numpy as np
from ms_engine import EVENT, STATE, valid_probabilities
from ms_v2 import infer, make_x


class Shadow:
    def __init__(self, folder, spec):
        name = "candidate-v2.joblib"
        model_path = folder / name
        if sha256(model_path.read_bytes()).hexdigest() != spec["files"][name]:
            raise ValueError("SHADOW_CHECKSUM")
        self.art = joblib.load(model_path)
        if self.art["version"] != "ms-candidate-2":
            raise ValueError("SHADOW_VERSION")

    @staticmethod
    def compare(primary, candidate):
        """Сравнение событий на закрытии t, без формирования действия."""
        v1 = EVENT.index(primary) - 1
        v2 = EVENT.index(candidate["predicted_turn_event"]) - 1
        if not candidate["lastVolumePositive"]:
            v1 = v2 = 0
        return dict(unionEvent=EVENT[int(np.sign(v1+v2))+1],
                    consensusEvent=EVENT[1+v1] if v1 == v2 else EVENT[1],
                    opposite=bool(v1*v2 < 0))

    def score(self, item):
        return self.score_many([item])[0]

    def score_many(self, items):
        window = np.asarray([a["features"] for a in items], dtype=float)
        stamp = np.array([a["windowEndTimestamp"] for a in items], dtype=np.int64)
        liquid = window[:, -1, 5] > 0
        scores, labels = infer(self.art, make_x(window, stamp), liquid)
        result = []
        for i in range(len(items)):
            if not all(valid_probabilities(scores[k][i:i+1]) for k in ("h3","state")):
                raise ValueError("SHADOW_PROBABILITIES")
            result.append({
                "status": "OK",
                "modelVersion": self.art["version"],
                "lastVolumePositive": bool(liquid[i]),
                "predicted_turn_event": EVENT[1 + int(labels["h3"][i])],
                "predicted_turn_state": STATE[1 + int(labels["state"][i])],
                "event_probabilities": dict(zip(EVENT, map(float, scores["h3"][i]))),
                "state_probabilities": dict(zip(STATE, map(float, scores["state"][i]))),
            })
        return result
