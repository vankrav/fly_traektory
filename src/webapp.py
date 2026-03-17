from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from data.dataset import build_trajectories, load_processed_dataset, load_split_indices
from generate import choose_seed_segments
from models.lstm_predictor import LSTMTrajectoryPredictor


def rollout_with_soft_walls(
    model: torch.nn.Module,
    seed_history_xyz: np.ndarray,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    steps: int,
    device: torch.device,
    rng: np.random.Generator,
    noise_scale: float,
    noise_correlation: float,
    jitter_scale: float,
    anti_stall_window: int,
    anti_stall_min_displacement: float,
    anti_stall_kick_scale: float,
    predict_delta: bool,
) -> np.ndarray:
    history = seed_history_xyz.copy()
    full_track = [p.copy() for p in history]
    generated = []
    prev_noise = np.zeros(3, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for _ in range(steps):
            hist_norm = (history - norm_mean) / norm_std
            inp = torch.tensor(hist_norm[None, ...], dtype=torch.float32, device=device)
            out_norm = model(inp).cpu().numpy()[0]
            if predict_delta:
                next_norm = hist_norm[-1] + out_norm
            else:
                next_norm = out_norm
            next_xyz = next_norm * norm_std + norm_mean
            delta_model = next_xyz - history[-1]

            recent = history[-8:]
            if len(recent) >= 3:
                local_deltas = recent[1:] - recent[:-1]
                local_std = np.std(local_deltas, axis=0).astype(np.float32)
            else:
                local_std = np.array([0.001, 0.001, 0.001], dtype=np.float32)
            local_std = np.clip(local_std, 1e-4, 0.02)

            white_noise = rng.normal(0.0, local_std * noise_scale, size=3).astype(np.float32)
            corr = float(np.clip(noise_correlation, 0.0, 0.99))
            stochastic = corr * prev_noise + (1.0 - corr) * white_noise
            jitter = rng.normal(0.0, local_std * jitter_scale, size=3).astype(np.float32)
            prev_noise = stochastic

            delta_total = delta_model + stochastic + jitter
            max_step = 0.05
            step_norm = float(np.linalg.norm(delta_total))
            if step_norm > max_step:
                delta_total *= max_step / step_norm
            next_xyz = history[-1] + delta_total

            if anti_stall_window > 1 and len(full_track) >= anti_stall_window:
                ref = full_track[-anti_stall_window]
                drift = float(np.linalg.norm(next_xyz - ref))
                if drift < anti_stall_min_displacement and anti_stall_kick_scale > 0.0:
                    recent_track = np.asarray(full_track[-anti_stall_window:], dtype=np.float32)
                    if len(recent_track) >= 2:
                        drift_dir = np.mean(recent_track[1:] - recent_track[:-1], axis=0).astype(np.float32)
                    else:
                        drift_dir = delta_model.astype(np.float32)
                    norm_dir = float(np.linalg.norm(drift_dir))
                    if norm_dir > 1e-8:
                        step_scale = max(0.001, 0.01 * anti_stall_kick_scale)
                        next_xyz = next_xyz + (drift_dir * (step_scale / norm_dir))
                    else:
                        next_xyz = next_xyz + np.array([0.001 * anti_stall_kick_scale, 0.0, 0.0], dtype=np.float32)

            generated.append(next_xyz.copy())
            full_track.append(next_xyz.copy())
            history = np.concatenate([history[1:], next_xyz[None, :]], axis=0)

    return np.asarray(generated, dtype=np.float32)


def trajectories_to_csv_bytes(trajectories: list[np.ndarray], sample_hz: float) -> bytes:
    dt = 1.0 / max(sample_hz, 1e-6)
    buffer = io.StringIO()
    buffer.write("sample_id,step,time_s,x,y,z\n")
    for sid, traj in enumerate(trajectories):
        for step, (x, y, z) in enumerate(traj):
            buffer.write(f"{sid},{step},{step * dt:.6f},{x:.8f},{y:.8f},{z:.8f}\n")
    return buffer.getvalue().encode("utf-8")


def make_figure(
    trajectories: list[np.ndarray],
    sample_hz: float,
) -> go.Figure:
    dt = 1.0 / max(sample_hz, 1e-6)
    fig = go.Figure()

    for i, traj in enumerate(trajectories):
        steps = np.arange(len(traj), dtype=np.int32)
        times = steps.astype(np.float32) * dt
        custom = np.column_stack([steps, times])
        hovertemplate = (
            "sample=%{fullData.name}<br>"
            "step=%{customdata[0]}<br>"
            "time=%{customdata[1]:.2f}s<br>"
            "x=%{x:.4f}<br>y=%{y:.4f}<br>z=%{z:.4f}<extra></extra>"
        )
        fig.add_trace(
            go.Scatter3d(
                x=traj[:, 0],
                y=traj[:, 1],
                z=traj[:, 2],
                mode="lines",
                name=f"sample_{i}",
                line={"width": 4},
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=traj[:, 0],
                y=traj[:, 1],
                z=traj[:, 2],
                mode="markers",
                name=f"sample_{i}",
                showlegend=False,
                marker={"size": 3, "color": "rgba(0,0,0,0.02)"},
                customdata=custom,
                hovertemplate=hovertemplate,
            )
        )

    fig.update_layout(
        title="Fruitfly trajectory generator",
        scene={"xaxis_title": "x", "yaxis_title": "y", "zaxis_title": "z", "aspectmode": "data"},
        margin={"l": 0, "r": 0, "b": 0, "t": 40},
    )
    return fig


@st.cache_resource
def load_model(checkpoint_path: str) -> tuple[torch.nn.Module, np.ndarray, np.ndarray, int, bool]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = checkpoint["model_config"]
    model = LSTMTrajectoryPredictor(
        input_size=3,
        hidden_size=int(model_cfg["hidden_size"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    norm_mean = np.asarray(checkpoint["norm_mean"], dtype=np.float32)
    norm_std = np.asarray(checkpoint["norm_std"], dtype=np.float32)
    history_len = int(checkpoint["history_len"])
    predict_delta = bool(model_cfg.get("predict_delta", False))
    return model, norm_mean, norm_std, history_len, predict_delta


@st.cache_data
def load_data(processed_dataset: str, splits_path: str) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    dataset = load_processed_dataset(Path(processed_dataset))
    trajectories = build_trajectories(dataset)
    all_xyz = dataset["xyz"].astype(np.float32)
    splits = load_split_indices(Path(splits_path))
    candidate_indices = splits["test"] if len(splits["test"]) > 0 else splits["val"]
    return trajectories, all_xyz, candidate_indices


def main() -> None:
    st.set_page_config(page_title="Генератор траекторий дрозофилы", layout="wide")
    st.title("Генератор траекторий дрозофилы")

    with st.sidebar:
        st.header("Файлы и пути")
        checkpoint_path = st.text_input(
            "Чекпоинт модели (LSTM)",
            value="outputs/baseline_lstm/artifacts/best_model.pt",
            help="Путь к .pt файлу с обученной LSTM-моделью, её нормировкой и параметрами.",
        )
        processed_dataset = st.text_input(
            "Датасет (processed .npz)",
            value="dataset/processed/fruitfly_trajectories.npz",
            help="NPZ с обработанными треками. Используется, чтобы взять реальные траектории и выбрать стартовые окна.",
        )
        splits_path = st.text_input(
            "Сплиты (splits .npz)",
            value="outputs/baseline_lstm/artifacts/splits.npz",
            help="NPZ со списками индексов train/val/test. Из test/val берём траектории для seed-окон.",
        )

        with st.expander("Пояснения к параметрам (читать один раз)", expanded=False):
            st.markdown(
                r"""
**Общий смысл**: мы берём небольшой кусок реальной траектории (seed), дальше модель LSTM предсказывает следующий шаг, а мы добавляем контролируемую «детализацию» (шум/дрожание).

- **Seed**: фиксирует случайность (выбор стартовых окон + шум).
- **Частота (Гц)**: переводит шаги в секунды в подсказках и CSV.
- **Длительность (сек)**: сколько шагов сгенерировать: \(steps = duration \times sample\_hz\).
- **Количество траекторий**: сколько независимых прогонов сделать.
- **Noise scale**: общий уровень стохастики поверх предсказаний модели (крупнее “шероховатость”).
- **Noise correlation**: насколько шум “инерционный” во времени. 0 — белый шум, ближе к 1 — плавные дрейфы.
- **Jitter scale**: мелкое дрожание (высокочастотная добавка).
- **Anti‑stall window**: окно, по которому проверяем «застревание» (мало сдвига).
- **Min displacement**: порог минимального смещения за окно — ниже считаем, что “застряли”.
- **Kick scale**: сила “пинка”, который помогает выйти из залипания.
                """
            )

        st.header("Время и дискретизация")
        sample_hz = st.number_input(
            "Частота дискретизации (Гц)",
            min_value=1.0,
            value=100.0,
            step=1.0,
            help="Используется для вычисления времени: time_s = step / sample_hz. На саму динамику модели не влияет.",
        )
        duration_sec = st.number_input(
            "Длительность (сек)",
            min_value=1.0,
            value=300.0,
            step=10.0,
            help="Длина генерируемого участка в секундах. Итоговые шаги: duration_sec * sample_hz.",
        )
        generate_steps = int(duration_sec * sample_hz)
        num_samples = st.slider(
            "Количество траекторий",
            min_value=1,
            max_value=6,
            value=1,
            help="Сколько независимых траекторий сгенерировать (каждая стартует из своего seed-окна).",
        )

        st.header("Детализация движения (стохастика)")
        seed = st.number_input(
            "Seed",
            min_value=0,
            value=42,
            step=1,
            help="Фиксирует случайность: выбор стартовых окон + шумовые добавки. Для повторяемости держи одинаковым.",
        )
        noise_scale = st.slider(
            "Noise scale (уровень стохастики)",
            0.0,
            2.0,
            0.62,
            0.01,
            help="Насколько сильно добавлять стохастику поверх шага модели. 0 — максимально “детерминированно”.",
        )
        noise_correlation = st.slider(
            "Noise correlation (корреляция по времени)",
            0.0,
            0.99,
            0.5,
            0.01,
            help="0 — шум независим по шагам, ближе к 1 — плавные дрейфы (инерционный шум).",
        )
        jitter_scale = st.slider(
            "Jitter scale (мелкое дрожание)",
            0.0,
            1.5,
            0.28,
            0.01,
            help="Высокочастотная добавка для локальной “неровности” траектории.",
        )

        st.header("Антизалипание (anti‑stall)")
        anti_stall_window = st.slider(
            "Окно (шаги)",
            20,
            400,
            120,
            10,
            help="Сколько последних шагов сравниваем, чтобы понять, что траектория “застряла”.",
        )
        anti_stall_min_disp = st.slider(
            "Мин. смещение за окно",
            0.0,
            0.05,
            0.0,
            0.001,
            help="Если смещение меньше этого порога — добавим “пинок” (kick), чтобы выйти из залипания.",
        )
        anti_stall_kick = st.slider(
            "Kick scale (сила пинка)",
            0.0,
            2.0,
            0.0,
            0.01,
            help="Насколько сильным будет добавочный импульс, когда сработало anti‑stall.",
        )

    model, norm_mean, norm_std, history_len, predict_delta = load_model(checkpoint_path)
    trajectories, all_xyz, candidate_indices = load_data(processed_dataset, splits_path)

    default_min = all_xyz.min(axis=0)
    default_max = all_xyz.max(axis=0)
    default_center = (default_min + default_max) / 2.0

    st.subheader("Стартовая точка (пост-сдвиг траектории)")
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        x0 = st.number_input(
            "x0",
            value=float(default_center[0]),
            format="%.6f",
            help="Желаемая стартовая координата X. После генерации вся траектория будет сдвинута так, чтобы первая точка стала (x0,y0,z0).",
        )
    with sc2:
        y0 = st.number_input(
            "y0",
            value=float(default_center[1]),
            format="%.6f",
            help="Желаемая стартовая координата Y. Сдвиг применяется ко всей траектории одинаково.",
        )
    with sc3:
        z0 = st.number_input(
            "z0",
            value=float(default_center[2]),
            format="%.6f",
            help="Желаемая стартовая координата Z. Важно: это сдвиг без ограничений стенками.",
        )
    apply_shift = st.checkbox(
        "Смещать траекторию к стартовой точке",
        value=True,
        help="Если выключить, траектория стартует из выбранного seed-окна датасета без пост-сдвига.",
    )

    run = st.button(
        "Сгенерировать траектории",
        type="primary",
        help="Запускает генерацию: выбор seed-окон, rollout LSTM и anti‑stall.",
    )

    if run:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rng = np.random.default_rng(int(seed))
        generated = []

        progress = st.progress(0.0)
        model = model.to(device)
        seeds = choose_seed_segments(
            trajectories=trajectories,
            candidate_indices=candidate_indices,
            history_len=history_len,
            num_samples=num_samples,
            seed=int(seed),
        )
        for i, seed_hist in enumerate(seeds):
            traj = rollout_with_soft_walls(
                model=model,
                seed_history_xyz=seed_hist,
                norm_mean=norm_mean,
                norm_std=norm_std,
                steps=generate_steps,
                device=device,
                rng=rng,
                noise_scale=float(noise_scale),
                noise_correlation=float(noise_correlation),
                jitter_scale=float(jitter_scale),
                anti_stall_window=int(anti_stall_window),
                anti_stall_min_displacement=float(anti_stall_min_disp),
                anti_stall_kick_scale=float(anti_stall_kick),
                predict_delta=predict_delta,
            )
            if apply_shift:
                desired_start = np.array([x0, y0, z0], dtype=np.float32)
                offset = desired_start - traj[0]
                traj = traj + offset
            generated.append(traj)
            progress.progress((i + 1) / len(seeds))

        fig = make_figure(
            trajectories=generated,
            sample_hz=float(sample_hz),
        )
        st.plotly_chart(fig, use_container_width=True)

        csv_bytes = trajectories_to_csv_bytes(generated, sample_hz=float(sample_hz))
        html_text = fig.to_html(include_plotlyjs="cdn")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        st.download_button(
            "Скачать CSV",
            data=csv_bytes,
            file_name=f"generated_trajectories_{stamp}.csv",
            mime="text/csv",
            help="CSV: sample_id, step, time_s, x, y, z",
        )
        st.download_button(
            "Скачать HTML (3D график)",
            data=html_text.encode("utf-8"),
            file_name=f"generated_trajectories_3d_{stamp}.html",
            mime="text/html",
            help="Самодостаточная HTML-страница с 3D визуализацией Plotly и hover-подсказками.",
        )

        save_dir = Path("outputs/webapp_runs")
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / f"generated_trajectories_{stamp}.csv").write_bytes(csv_bytes)
        (save_dir / f"generated_trajectories_3d_{stamp}.html").write_text(html_text)
        st.success(f"Сохранено в {save_dir}")


if __name__ == "__main__":
    main()
