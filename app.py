"""Placement Data Insights — Streamlit Web Application."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from modules.analysis import (
    compute_branch_analysis,
    compute_cgpa_summary,
    compute_company_analysis,
    compute_kpis,
    get_placed_records,
)
from modules.data_processing import (
    DataQualitySummary,
    clean_and_validate_data,
    filter_by_min_cgpa,
    load_csv_file,
)
from modules.prediction import predict_package_for_cgpa, train_package_model
from modules.visualizations import (
    plot_actual_vs_predicted,
    plot_branch_avg_package,
    plot_branch_comparison,
    plot_cgpa_vs_package,
    plot_company_offers,
    plot_company_packages,
    plot_regression_fit,
)

APP_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = APP_DIR / "data" / "sample_placement.csv"

NAV_SECTIONS = [
    "Dashboard Overview",
    "Upload Placement Data",
    "Branch-wise Analysis",
    "Company-wise Analysis",
    "CGPA Analysis",
    "Package Prediction",
    "About Project",
]


def inject_custom_css() -> None:
    """Apply Navy Blue, White, and Glowing Blue theme with 3D floating card styles."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body {
            background: linear-gradient(155deg, #EEF5FF 0%, #FFFFFF 48%, #E2EEFF 100%);
            min-height: 100%;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }

        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background: transparent !important;
            color: #0F172A;
        }

        [data-testid="stAppViewContainer"] {
            position: relative;
            z-index: 1;
        }

        /* Hide zero-height animation injector iframe */
        iframe[height="0"] {
            display: block;
            height: 0 !important;
            min-height: 0 !important;
            border: none !important;
        }

        .element-container:has(iframe[height="0"]) {
            margin: 0 !important;
            padding: 0 !important;
            height: 0 !important;
            overflow: hidden !important;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #06152B 0%, #0B2545 55%, #134074 100%);
            color: #FFFFFF;
            border-right: 1px solid rgba(96, 165, 250, 0.3);
            box-shadow: 4px 0 28px rgba(6, 21, 43, 0.25);
            z-index: 2;
        }

        section[data-testid="stSidebar"] * {
            color: #F8FAFC;
        }

        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.35rem;
        }

        section[data-testid="stSidebar"] .stRadio label {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(147, 197, 253, 0.16);
            border-radius: 10px;
            padding: 0.52rem 0.75rem;
            transition: all 0.22s ease;
            cursor: pointer;
        }

        section[data-testid="stSidebar"] .stRadio label:hover {
            background: rgba(59, 130, 246, 0.3);
            border-color: rgba(147, 197, 253, 0.55);
            box-shadow: 0 0 14px rgba(59, 130, 246, 0.28);
            transform: translateX(3px);
        }

        /* Sidebar brand box */
        .sidebar-brand {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.28), rgba(147, 197, 253, 0.12));
            border: 1px solid rgba(147, 197, 253, 0.38);
            border-radius: 14px;
            padding: 1rem 1rem 0.85rem 1rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.2), 0 0 18px rgba(59, 130, 246, 0.18);
        }

        .sidebar-brand h2 {
            margin: 0;
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }

        .sidebar-brand p {
            margin: 0.25rem 0 0 0;
            font-size: 0.78rem;
            color: #BFDBFE;
        }

        .sidebar-section-title {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93C5FD !important;
            margin: 0.85rem 0 0.45rem 0;
        }

        /* Hero Banner */
        .hero-banner {
            position: relative;
            overflow: hidden;
            background: linear-gradient(120deg, #071933 0%, #0B2545 45%, #1D5B9B 100%);
            border-radius: 18px;
            padding: 1.55rem 1.85rem;
            color: #FFFFFF;
            box-shadow: 0 16px 34px rgba(11, 37, 69, 0.22), 0 0 26px rgba(59, 130, 246, 0.18);
            margin-bottom: 1.25rem;
            border: 1px solid rgba(147, 197, 253, 0.38);
            transition: box-shadow 0.28s ease, transform 0.28s ease;
        }

        .hero-banner::after {
            content: "";
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at 85% 20%, rgba(56, 189, 248, 0.22), transparent 55%);
            pointer-events: none;
        }

        .hero-banner h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }

        .hero-banner p {
            margin: 0.4rem 0 0 0;
            font-size: 0.96rem;
            color: #DBEAFE;
        }

        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.85rem;
        }

        .badge-pill {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(191, 219, 254, 0.4);
            border-radius: 999px;
            padding: 0.26rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #EFF6FF;
            box-shadow: 0 0 10px rgba(56, 189, 248, 0.14);
        }

        /* Gentle 3D Float Keyframes */
        @keyframes pdiFloat {
            0%, 100% {
                transform: perspective(950px) translate3d(0, 0px, 0) rotateX(0deg) rotateY(0deg);
            }
            50% {
                transform: perspective(950px) translate3d(0, -5px, 0) rotateX(0.6deg) rotateY(-0.4deg);
            }
        }

        /* 3D Floating Glass-style KPI Cards */
        .kpi-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.9), rgba(239, 246, 255, 0.78));
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(147, 197, 253, 0.72);
            border-top: 4px solid #1D5B9B;
            border-radius: 16px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 10px 26px rgba(11, 37, 69, 0.08), 0 0 0 1px rgba(255, 255, 255, 0.5) inset;
            margin-bottom: 0.75rem;
            transform-style: preserve-3d;
            will-change: transform, box-shadow;
            animation: pdiFloat 5.6s ease-in-out infinite;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.25s ease,
                        border-color 0.25s ease;
        }

        [data-testid="column"]:nth-child(2) .kpi-card {
            animation-delay: -1.8s;
        }

        [data-testid="column"]:nth-child(3) .kpi-card {
            animation-delay: -3.4s;
        }

        [data-testid="column"]:nth-child(4) .kpi-card {
            animation-delay: -2.6s;
        }

        .kpi-card::before {
            content: "";
            position: absolute;
            inset: 0;
            background: radial-gradient(
                circle at var(--gx, 50%) var(--gy, 50%),
                rgba(56, 189, 248, 0.24),
                transparent 62%
            );
            opacity: 0;
            transition: opacity 0.25s ease;
            pointer-events: none;
        }

        .kpi-card[data-tilting="true"],
        .glass-panel[data-tilting="true"],
        .prediction-result-card[data-tilting="true"] {
            animation: none !important;
        }

        .kpi-card:hover {
            border-color: rgba(59, 130, 246, 0.8);
            box-shadow: 0 20px 40px rgba(11, 37, 69, 0.16), 0 0 26px rgba(59, 130, 246, 0.26);
        }

        .kpi-card:hover::before,
        .glass-panel:hover::before,
        .prediction-result-card:hover::before {
            opacity: 1;
        }

        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #475569;
            margin-bottom: 0.3rem;
            transform: translateZ(14px);
        }

        .kpi-value {
            font-size: 1.68rem;
            font-weight: 800;
            color: #0B2545;
            line-height: 1.15;
            margin-bottom: 0.22rem;
            transform: translateZ(24px);
        }

        .kpi-sub {
            font-size: 0.78rem;
            color: #1D5B9B;
            font-weight: 600;
            transform: translateZ(12px);
        }

        /* 3D Floating Glass Info Panel */
        .glass-panel {
            position: relative;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.86);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(147, 197, 253, 0.72);
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            box-shadow: 0 10px 26px rgba(11, 37, 69, 0.07);
            margin-bottom: 1rem;
            transform-style: preserve-3d;
            will-change: transform, box-shadow;
            animation: pdiFloat 6.4s ease-in-out infinite;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.25s ease,
                        border-color 0.25s ease;
        }

        .glass-panel::before,
        .prediction-result-card::before {
            content: "";
            position: absolute;
            inset: 0;
            background: radial-gradient(
                circle at var(--gx, 50%) var(--gy, 50%),
                rgba(56, 189, 248, 0.2),
                transparent 65%
            );
            opacity: 0;
            transition: opacity 0.25s ease;
            pointer-events: none;
        }

        .glass-panel:hover {
            border-color: rgba(59, 130, 246, 0.75);
            box-shadow: 0 18px 36px rgba(11, 37, 69, 0.14), 0 0 22px rgba(59, 130, 246, 0.2);
        }

        .prediction-result-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #071933 0%, #0B2545 45%, #1D5B9B 100%);
            color: #FFFFFF;
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 14px 32px rgba(11, 37, 69, 0.24), 0 0 24px rgba(56, 189, 248, 0.2);
            border: 1px solid rgba(147, 197, 253, 0.45);
            margin: 0.75rem 0 1rem 0;
            transform-style: preserve-3d;
            will-change: transform, box-shadow;
            animation: pdiFloat 5.8s ease-in-out infinite;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.25s ease,
                        border-color 0.25s ease;
        }

        .prediction-result-card:hover {
            border-color: rgba(125, 211, 252, 0.85);
            box-shadow: 0 22px 42px rgba(11, 37, 69, 0.3), 0 0 32px rgba(56, 189, 248, 0.35);
        }

        .prediction-result-card .pred-title {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #BFDBFE;
            font-weight: 700;
        }

        .prediction-result-card .pred-amount {
            font-size: 2.25rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0.2rem 0;
            text-shadow: 0 0 18px rgba(56, 189, 248, 0.35);
        }

        .prediction-result-card .pred-note {
            font-size: 0.84rem;
            color: #E0F2FE;
        }

        /* Chart card framing */
        [data-testid="stPlotlyChart"] {
            background: rgba(255, 255, 255, 0.84);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(191, 219, 254, 0.7);
            border-radius: 16px;
            padding: 0.45rem;
            box-shadow: 0 8px 24px rgba(11, 37, 69, 0.06);
            transition: box-shadow 0.25s ease, border-color 0.25s ease;
        }

        [data-testid="stPlotlyChart"]:hover {
            border-color: rgba(59, 130, 246, 0.55);
            box-shadow: 0 14px 30px rgba(11, 37, 69, 0.11), 0 0 18px rgba(59, 130, 246, 0.14);
        }

        /* Buttons & Inputs */
        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(135deg, #0B2545 0%, #1D5B9B 100%);
            color: #FFFFFF;
            border: 1px solid rgba(147, 197, 253, 0.35);
            border-radius: 10px;
            padding: 0.5rem 1.1rem;
            font-weight: 600;
            box-shadow: 0 6px 16px rgba(11, 37, 69, 0.18);
            transition: all 0.2s ease;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            background: linear-gradient(135deg, #134074 0%, #2563EB 100%);
            color: #FFFFFF;
            box-shadow: 0 8px 22px rgba(37, 99, 235, 0.35), 0 0 16px rgba(56, 189, 248, 0.35);
            transform: translateY(-1px);
        }

        /* Block container spacing */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }

        /* Responsive adjustments */
        @media (max-width: 768px) {
            .hero-banner {
                padding: 1.15rem 1.2rem;
            }
            .hero-banner h1 {
                font-size: 1.4rem;
            }
            .kpi-value {
                font-size: 1.38rem;
            }
            .kpi-card, .glass-panel, .prediction-result-card {
                animation: none;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            .kpi-card, .glass-panel, .prediction-result-card {
                animation: none !important;
                transition: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_interactive_animations() -> None:
    """Inject lightweight 3D Particle Sphere, Glowing Cursor, and 3D Card Tilt effects."""
    components.html(
        """
        <script>
        (function () {
            try {
                const win = window.parent;
                const doc = win.document;
                if (!win || !doc || !doc.body) return;

                const prefersReduced =
                    win.matchMedia && win.matchMedia("(prefers-reduced-motion: reduce)").matches;
                const isFinePointer =
                    win.matchMedia && win.matchMedia("(pointer: fine)").matches;

                // Ensure global cursor & canvas styles exist in parent document
                if (!doc.getElementById("pdi-fx-style")) {
                    const style = doc.createElement("style");
                    style.id = "pdi-fx-style";
                    style.textContent = `
                        #pdi-particle-sphere {
                            position: fixed;
                            inset: 0;
                            width: 100vw;
                            height: 100vh;
                            pointer-events: none;
                            z-index: 0;
                        }
                        #pdi-glow-aura, #pdi-glow-ring, #pdi-glow-core {
                            position: fixed;
                            top: 0;
                            left: 0;
                            pointer-events: none;
                            z-index: 99999;
                            border-radius: 50%;
                            opacity: 0;
                            will-change: transform, opacity;
                            transition: opacity 0.25s ease;
                        }
                        #pdi-glow-aura {
                            width: 120px;
                            height: 120px;
                            margin-left: -60px;
                            margin-top: -60px;
                            background: radial-gradient(circle, rgba(56, 189, 248, 0.20) 0%, rgba(37, 99, 235, 0.08) 45%, transparent 72%);
                            filter: blur(4px);
                        }
                        #pdi-glow-ring {
                            width: 32px;
                            height: 32px;
                            margin-left: -16px;
                            margin-top: -16px;
                            border: 1.5px solid rgba(56, 189, 248, 0.65);
                            box-shadow: 0 0 18px rgba(59, 130, 246, 0.45), inset 0 0 10px rgba(147, 197, 253, 0.25);
                            transition: opacity 0.25s ease, width 0.18s ease, height 0.18s ease, margin 0.18s ease, border-color 0.18s ease;
                        }
                        #pdi-glow-ring.is-hovering {
                            width: 46px;
                            height: 46px;
                            margin-left: -23px;
                            margin-top: -23px;
                            border-color: rgba(14, 165, 233, 0.9);
                            box-shadow: 0 0 24px rgba(56, 189, 248, 0.65), inset 0 0 14px rgba(191, 219, 254, 0.35);
                        }
                        #pdi-glow-core {
                            width: 8px;
                            height: 8px;
                            margin-left: -4px;
                            margin-top: -4px;
                            background: #38BDF8;
                            box-shadow: 0 0 12px #38BDF8, 0 0 22px #2563EB;
                        }
                    `;
                    doc.head.appendChild(style);
                }

                // Prevent duplicate initialization across Streamlit reruns
                if (
                    win.__pdiAnimationsReady &&
                    doc.getElementById("pdi-particle-sphere") &&
                    doc.getElementById("pdi-fx-style")
                ) {
                    return;
                }
                win.__pdiAnimationsReady = true;

                // ------------------------------------------------------------------
                // 1. Rotating 3D Particle Sphere Background
                // ------------------------------------------------------------------
                let canvas = doc.getElementById("pdi-particle-sphere");
                if (!canvas) {
                    canvas = doc.createElement("canvas");
                    canvas.id = "pdi-particle-sphere";
                    doc.body.prepend(canvas);
                }
                const ctx = canvas.getContext("2d");

                const NUM_PARTICLES = 135;
                const particles = [];
                const goldenAngle = Math.PI * (3 - Math.sqrt(5));
                for (let i = 0; i < NUM_PARTICLES; i++) {
                    const y = 1 - (i / (NUM_PARTICLES - 1)) * 2;
                    const r = Math.sqrt(Math.max(0, 1 - y * y));
                    const theta = goldenAngle * i;
                    particles.push({
                        x: Math.cos(theta) * r,
                        y: y,
                        z: Math.sin(theta) * r,
                        size: i % 5 === 0 ? 2.8 : 1.9,
                        hue: i % 3 === 0 ? "56, 189, 248" : i % 2 === 0 ? "37, 99, 235" : "11, 37, 69"
                    });
                }

                let vw = 0;
                let vh = 0;
                let dpr = 1;
                function resizeCanvas() {
                    dpr = Math.min(win.devicePixelRatio || 1, 2);
                    vw = win.innerWidth;
                    vh = win.innerHeight;
                    canvas.width = Math.floor(vw * dpr);
                    canvas.height = Math.floor(vh * dpr);
                    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
                }
                resizeCanvas();
                win.addEventListener("resize", resizeCanvas, { passive: true });

                let rotY = 0;
                let rotX = 0.28;
                let pointerNormX = 0;
                let pointerNormY = 0;

                function drawSphere() {
                    ctx.clearRect(0, 0, vw, vh);

                    const isMobile = vw < 768;
                    const cx = isMobile ? vw * 0.5 : vw * 0.72;
                    const cy = isMobile ? vh * 0.52 : vh * 0.5;
                    const radius = Math.min(vw, vh) * (isMobile ? 0.30 : 0.27);
                    const focal = 680;

                    // Ambient radial glow behind sphere
                    const halo = ctx.createRadialGradient(cx, cy, radius * 0.12, cx, cy, radius * 1.35);
                    halo.addColorStop(0, "rgba(56, 189, 248, 0.13)");
                    halo.addColorStop(0.55, "rgba(37, 99, 235, 0.06)");
                    halo.addColorStop(1, "rgba(255, 255, 255, 0)");
                    ctx.fillStyle = halo;
                    ctx.beginPath();
                    ctx.arc(cx, cy, radius * 1.35, 0, Math.PI * 2);
                    ctx.fill();

                    const tiltX = rotX + pointerNormY * 0.25;
                    const tiltY = rotY + pointerNormX * 0.35;
                    const cosY = Math.cos(tiltY);
                    const sinY = Math.sin(tiltY);
                    const cosX = Math.cos(tiltX);
                    const sinX = Math.sin(tiltX);

                    const projected = [];
                    for (let i = 0; i < particles.length; i++) {
                        const p = particles[i];
                        // Rotate around Y
                        const x1 = p.x * cosY - p.z * sinY;
                        const z1 = p.z * cosY + p.x * sinY;
                        // Rotate around X
                        const y2 = p.y * cosX - z1 * sinX;
                        const z2 = z1 * cosX + p.y * sinX;

                        const px = x1 * radius;
                        const py = y2 * radius;
                        const pz = z2 * radius;

                        const scale = focal / (focal - pz);
                        projected.push({
                            sx: cx + px * scale,
                            sy: cy + py * scale,
                            z: z2,
                            scale: scale,
                            size: p.size,
                            hue: p.hue
                        });
                    }

                    // Depth sort back-to-front
                    projected.sort((a, b) => a.z - b.z);

                    // Subtle connecting lines between nearby front-hemisphere particles
                    const front = projected.filter((pt) => pt.z > 0.05);
                    const maxDistSq = (radius * 0.42) * (radius * 0.42);
                    ctx.lineWidth = 0.85;
                    for (let i = 0; i < front.length; i++) {
                        const a = front[i];
                        for (let j = i + 1; j < front.length; j++) {
                            const b = front[j];
                            const dx = a.sx - b.sx;
                            const dy = a.sy - b.sy;
                            const distSq = dx * dx + dy * dy;
                            if (distSq < maxDistSq) {
                                const alpha = (1 - distSq / maxDistSq) * 0.14 * Math.min(a.z, b.z);
                                if (alpha > 0.015) {
                                    ctx.strokeStyle = `rgba(37, 99, 235, ${alpha.toFixed(3)})`;
                                    ctx.beginPath();
                                    ctx.moveTo(a.sx, a.sy);
                                    ctx.lineTo(b.sx, b.sy);
                                    ctx.stroke();
                                }
                            }
                        }
                    }

                    // Draw particles with soft glowing aura
                    for (let i = 0; i < projected.length; i++) {
                        const pt = projected[i];
                        const depthFactor = (pt.z + 1) * 0.5; // 0 (back) .. 1 (front)
                        const alpha = 0.15 + depthFactor * 0.72;
                        const r = pt.size * pt.scale * (0.7 + depthFactor * 0.55);

                        if (depthFactor > 0.48) {
                            const glowR = r * 3.4;
                            const g = ctx.createRadialGradient(pt.sx, pt.sy, 0, pt.sx, pt.sy, glowR);
                            g.addColorStop(0, `rgba(${pt.hue}, ${(alpha * 0.55).toFixed(3)})`);
                            g.addColorStop(1, `rgba(${pt.hue}, 0)`);
                            ctx.fillStyle = g;
                            ctx.beginPath();
                            ctx.arc(pt.sx, pt.sy, glowR, 0, Math.PI * 2);
                            ctx.fill();
                        }

                        ctx.fillStyle = `rgba(${pt.hue}, ${alpha.toFixed(3)})`;
                        ctx.beginPath();
                        ctx.arc(pt.sx, pt.sy, r, 0, Math.PI * 2);
                        ctx.fill();
                    }
                }

                // ------------------------------------------------------------------
                // 2. Custom Glowing Cursor + 3. 3D Floating Card Tilt
                // ------------------------------------------------------------------
                let auraEl = null;
                let ringEl = null;
                let coreEl = null;

                if (isFinePointer && !prefersReduced) {
                    auraEl = doc.getElementById("pdi-glow-aura");
                    ringEl = doc.getElementById("pdi-glow-ring");
                    coreEl = doc.getElementById("pdi-glow-core");

                    if (!auraEl) {
                        auraEl = doc.createElement("div");
                        auraEl.id = "pdi-glow-aura";
                        doc.body.appendChild(auraEl);
                    }
                    if (!ringEl) {
                        ringEl = doc.createElement("div");
                        ringEl.id = "pdi-glow-ring";
                        doc.body.appendChild(ringEl);
                    }
                    if (!coreEl) {
                        coreEl = doc.createElement("div");
                        coreEl.id = "pdi-glow-core";
                        doc.body.appendChild(coreEl);
                    }
                }

                let mouseX = -200;
                let mouseY = -200;
                let auraX = -200;
                let auraY = -200;
                let ringX = -200;
                let ringY = -200;
                let coreX = -200;
                let coreY = -200;
                let cursorVisible = false;
                let activeCard = null;

                function resetCard(card) {
                    if (!card) return;
                    card.removeAttribute("data-tilting");
                    card.style.removeProperty("transform");
                    card.style.removeProperty("--gx");
                    card.style.removeProperty("--gy");
                }

                doc.addEventListener(
                    "mousemove",
                    function (e) {
                        mouseX = e.clientX;
                        mouseY = e.clientY;
                        pointerNormX = (mouseX / Math.max(vw, 1) - 0.5) * 2;
                        pointerNormY = (mouseY / Math.max(vh, 1) - 0.5) * 2;

                        if (auraEl && !cursorVisible) {
                            cursorVisible = true;
                            auraX = ringX = coreX = mouseX;
                            auraY = ringY = coreY = mouseY;
                            auraEl.style.opacity = "1";
                            ringEl.style.opacity = "1";
                            coreEl.style.opacity = "1";
                        }

                        const targetEl =
                            e.target && typeof e.target.closest === "function"
                                ? e.target
                                : e.target && e.target.parentElement
                                ? e.target.parentElement
                                : null;

                        if (ringEl) {
                            const interactive = targetEl
                                ? targetEl.closest(
                                      "a, button, input, select, textarea, [role='slider'], [role='button'], .kpi-card, .glass-panel, .prediction-result-card, label"
                                  )
                                : null;
                            if (interactive) {
                                ringEl.classList.add("is-hovering");
                            } else {
                                ringEl.classList.remove("is-hovering");
                            }
                        }

                        if (!prefersReduced && isFinePointer) {
                            const card = targetEl
                                ? targetEl.closest(".kpi-card, .glass-panel, .prediction-result-card")
                                : null;
                            if (activeCard && activeCard !== card) {
                                resetCard(activeCard);
                            }
                            activeCard = card;

                            if (card) {
                                const rect = card.getBoundingClientRect();
                                const px = Math.min(Math.max((e.clientX - rect.left) / Math.max(rect.width, 1), 0), 1);
                                const py = Math.min(Math.max((e.clientY - rect.top) / Math.max(rect.height, 1), 0), 1);
                                const maxTilt = card.classList.contains("kpi-card") ? 8.5 : 4.2;
                                const rx = (0.5 - py) * maxTilt * 2;
                                const ry = (px - 0.5) * maxTilt * 2;

                                card.setAttribute("data-tilting", "true");
                                card.style.setProperty("--gx", `${(px * 100).toFixed(1)}%`);
                                card.style.setProperty("--gy", `${(py * 100).toFixed(1)}%`);
                                card.style.transform = `perspective(950px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateY(-6px) scale(1.015)`;
                            }
                        }
                    },
                    { passive: true }
                );

                doc.documentElement.addEventListener(
                    "mouseleave",
                    function () {
                        cursorVisible = false;
                        if (auraEl) {
                            auraEl.style.opacity = "0";
                            ringEl.style.opacity = "0";
                            coreEl.style.opacity = "0";
                        }
                        if (activeCard) {
                            resetCard(activeCard);
                            activeCard = null;
                        }
                    },
                    { passive: true }
                );

                function tick() {
                    if (!doc.hidden) {
                        if (!prefersReduced) {
                            rotY += 0.0032;
                            rotX = 0.26 + Math.sin(rotY * 0.45) * 0.08;
                        }
                        drawSphere();

                        if (auraEl && cursorVisible) {
                            auraX += (mouseX - auraX) * 0.14;
                            auraY += (mouseY - auraY) * 0.14;
                            ringX += (mouseX - ringX) * 0.24;
                            ringY += (mouseY - ringY) * 0.24;
                            coreX += (mouseX - coreX) * 0.42;
                            coreY += (mouseY - coreY) * 0.42;

                            auraEl.style.transform = `translate3d(${auraX.toFixed(1)}px, ${auraY.toFixed(1)}px, 0)`;
                            ringEl.style.transform = `translate3d(${ringX.toFixed(1)}px, ${ringY.toFixed(1)}px, 0)`;
                            coreEl.style.transform = `translate3d(${coreX.toFixed(1)}px, ${coreY.toFixed(1)}px, 0)`;
                        }
                    }

                    if (!prefersReduced) {
                        win.requestAnimationFrame(tick);
                    }
                }

                if (prefersReduced) {
                    drawSphere();
                } else {
                    win.requestAnimationFrame(tick);
                }
            } catch (err) {
                // Fail silently if parent DOM access is restricted
            }
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    """Render a glass-style KPI card with escaped text."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badges: list[str]) -> None:
    """Render the navy gradient page header with status badges."""
    badges_html = "".join(
        f'<span class="badge-pill">{html.escape(badge)}</span>' for badge in badges
    )
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
            <div class="hero-badges">{badges_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state() -> None:
    """Load the demonstration sample dataset into session_state on initial run."""
    if "active_df" not in st.session_state:
        try:
            raw_sample = load_csv_file(SAMPLE_CSV_PATH)
            cleaned_df, summary = clean_and_validate_data(raw_sample)
            st.session_state["active_df"] = cleaned_df
            st.session_state["data_summary"] = summary
            st.session_state["dataset_name"] = "sample_placement.csv (Demo Data)"
            st.session_state["is_demo_data"] = True
        except Exception as exc:
            st.session_state["active_df"] = pd.DataFrame(
                columns=["Branch", "CGPA", "Company", "Package", "Placement_Status"]
            )
            st.session_state["data_summary"] = None
            st.session_state["dataset_name"] = "Unavailable"
            st.session_state["is_demo_data"] = True
            st.session_state["startup_error"] = str(exc)


def render_sidebar(active_df: pd.DataFrame) -> tuple[str, float, pd.DataFrame]:
    """Render sidebar navigation and interactive minimum CGPA filter."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>Placement Data Insights</h2>
                <p>Campus Analytics &amp; Package Estimator</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-title">Navigation</div>', unsafe_allow_html=True)
        selected_section = st.radio(
            "Navigate to",
            NAV_SECTIONS,
            label_visibility="collapsed",
        )

        st.markdown(
            '<div class="sidebar-section-title">Minimum CGPA Filter</div>',
            unsafe_allow_html=True,
        )

        if active_df.empty:
            min_cgpa = st.slider(
                "Minimum CGPA",
                min_value=0.0,
                max_value=10.0,
                value=0.0,
                step=0.1,
                disabled=True,
            )
            filtered_df = active_df.copy()
        else:
            data_min = float(active_df["CGPA"].min())
            data_max = float(active_df["CGPA"].max())
            slider_min = round(max(0.0, data_min - 0.5), 1)
            slider_max = round(min(10.0, data_max), 1)
            if slider_min >= slider_max:
                slider_min = 0.0
                slider_max = 10.0

            min_cgpa = st.slider(
                "Minimum CGPA",
                min_value=float(slider_min),
                max_value=float(slider_max),
                value=float(slider_min),
                step=0.1,
                help="Dynamically filters student and placement records across all dashboards.",
            )
            filtered_df = filter_by_min_cgpa(active_df, min_cgpa)

        dataset_label = st.session_state.get("dataset_name", "Sample Dataset")
        st.markdown("---")
        st.markdown(
            f"**Active Dataset:** `{dataset_label}`\n\n"
            f"**Filtered Records:** `{len(filtered_df)}` of `{len(active_df)}`"
        )

    return selected_section, min_cgpa, filtered_df


def render_kpi_grid(kpis: dict[str, float | int]) -> None:
    """Display the 6 required KPI cards in a responsive 3x2 grid."""
    row1 = st.columns(3)
    with row1[0]:
        render_kpi_card(
            "Total Students",
            f"{kpis['total_students']:,}",
            "Records matching active CGPA filter",
        )
    with row1[1]:
        render_kpi_card(
            "Total Placement Offers",
            f"{kpis['total_offers']:,}",
            f"Placement Rate: {kpis['placement_rate']:.1f}%",
        )
    with row1[2]:
        render_kpi_card(
            "Total Companies",
            f"{kpis['total_companies']:,}",
            "Unique recruiting organizations",
        )

    row2 = st.columns(3)
    with row2[0]:
        render_kpi_card(
            "Average Package",
            f"{kpis['average_package']:.2f} LPA",
            f"Median: {kpis['median_package']:.2f} LPA",
        )
    with row2[1]:
        render_kpi_card(
            "Highest Package",
            f"{kpis['highest_package']:.2f} LPA",
            "Top compensation offered",
        )
    with row2[2]:
        render_kpi_card(
            "Number of Branches",
            f"{kpis['num_branches']:,}",
            "Academic departments represented",
        )


def render_dashboard_overview(filtered_df: pd.DataFrame, min_cgpa: float) -> None:
    """Section 1: Executive Dashboard Overview."""
    dataset_badge = (
        "Demo Dataset (Sample Records)"
        if st.session_state.get("is_demo_data", True)
        else f"Uploaded: {st.session_state.get('dataset_name', 'Custom CSV')}"
    )
    render_hero(
        "Placement Data Insights",
        "Interactive campus placement analytics across branches, recruiters, CGPA bands, and compensation trends.",
        [dataset_badge, f"Min CGPA >= {min_cgpa:.1f}", f"{len(filtered_df)} Active Records"],
    )

    if filtered_df.empty:
        st.warning(
            "No records match the current Minimum CGPA filter. Lower the CGPA slider in the sidebar to view placement insights."
        )
        return

    kpis = compute_kpis(filtered_df)
    render_kpi_grid(kpis)

    branch_df = compute_branch_analysis(filtered_df)
    company_df = compute_company_analysis(filtered_df)
    placed_df = get_placed_records(filtered_df)

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            plot_branch_avg_package(branch_df),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            plot_company_offers(company_df, top_n=10),
            use_container_width=True,
        )

    st.plotly_chart(
        plot_cgpa_vs_package(placed_df, show_trendline=True),
        use_container_width=True,
    )

    with st.expander("Preview Filtered Placement Records", expanded=False):
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Dataset (CSV)",
            data=csv_bytes,
            file_name="filtered_placement_data.csv",
            mime="text/csv",
        )


def render_upload_section(active_df: pd.DataFrame) -> None:
    """Section 2: Upload, Validate, Clean, and Inspect Placement CSV Data."""
    render_hero(
        "Upload Placement Data",
        "Import placement records in CSV format with automated schema validation, missing-value handling, and deduplication.",
        ["Required Columns: Branch, CGPA, Company, Package", "Formats: UTF-8 / Latin-1 CSV"],
    )

    col_upload, col_template = st.columns([2.2, 1.0])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Choose a Placement CSV file",
            type=["csv"],
            help="CSV must include columns: Branch, CGPA, Company, Package (case-insensitive).",
        )
    with col_template:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("**Need a Sample Format?**")
        if SAMPLE_CSV_PATH.exists():
            sample_bytes = SAMPLE_CSV_PATH.read_bytes()
            st.download_button(
                label="Download Sample CSV",
                data=sample_bytes,
                file_name="sample_placement.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if not st.session_state.get("is_demo_data", True):
            if st.button("Reset to Sample Dataset", use_container_width=True):
                raw_sample = load_csv_file(SAMPLE_CSV_PATH)
                cleaned_df, summary = clean_and_validate_data(raw_sample)
                st.session_state["active_df"] = cleaned_df
                st.session_state["data_summary"] = summary
                st.session_state["dataset_name"] = "sample_placement.csv (Demo Data)"
                st.session_state["is_demo_data"] = True
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    opt_col1, opt_col2 = st.columns(2)
    with opt_col1:
        impute_missing = st.checkbox(
            "Impute missing CGPA / Package values using median",
            value=False,
            help="When unchecked, rows with missing or non-numeric CGPA/Package are removed during validation.",
        )
    with opt_col2:
        drop_duplicates = st.checkbox(
            "Remove exact duplicate records",
            value=True,
            help="Removes identical duplicate rows across Branch, CGPA, Company, and Package.",
        )

    if st.session_state.get("upload_success_msg"):
        st.success(st.session_state.pop("upload_success_msg"))

    if uploaded_file is not None:
        if st.button("Process & Load Uploaded CSV", type="primary"):
            try:
                raw_df = load_csv_file(uploaded_file)
                cleaned_df, summary = clean_and_validate_data(
                    raw_df,
                    impute_missing=impute_missing,
                    drop_duplicates=drop_duplicates,
                )
                st.session_state["active_df"] = cleaned_df
                st.session_state["data_summary"] = summary
                st.session_state["dataset_name"] = uploaded_file.name
                st.session_state["is_demo_data"] = False
                st.session_state["upload_success_msg"] = (
                    f"Successfully loaded '{uploaded_file.name}' with {summary.cleaned_rows} valid records."
                )
                st.rerun()
            except ValueError as exc:
                st.error(f"Validation Error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error while processing file: {exc}")

    summary: DataQualitySummary | None = st.session_state.get("data_summary")
    if summary is not None:
        st.subheader("Data Quality & Cleaning Summary")
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            render_kpi_card("Raw Rows", f"{summary.raw_rows:,}", "Rows read from CSV")
        with q2:
            render_kpi_card(
                "Valid Cleaned Rows",
                f"{summary.cleaned_rows:,}",
                f"{summary.placed_records} placed / {summary.unplaced_records} unplaced",
            )
        with q3:
            render_kpi_card(
                "Duplicates Removed",
                f"{summary.duplicates_removed:,}",
                "Exact duplicate records dropped",
            )
        with q4:
            render_kpi_card(
                "Invalid / Missing Handled",
                f"{summary.invalid_rows_dropped + summary.missing_values_handled:,}",
                f"{summary.invalid_rows_dropped} dropped, {summary.missing_values_handled} filled",
            )

        if summary.warnings:
            with st.expander("View Cleaning & Validation Notices", expanded=True):
                for msg in summary.warnings:
                    st.info(msg)

    st.subheader("Active Placement Dataset")
    if active_df.empty:
        st.info("No dataset is currently loaded.")
        return

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        branches = ["All"] + sorted(active_df["Branch"].unique().tolist())
        selected_branch = st.selectbox("Filter Table by Branch", branches)
    with f_col2:
        statuses = ["All", "Placed", "Not Placed"]
        selected_status = st.selectbox("Filter Table by Placement Status", statuses)

    display_df = active_df.copy()
    if selected_branch != "All":
        display_df = display_df[display_df["Branch"] == selected_branch]
    if selected_status != "All":
        display_df = display_df[display_df["Placement_Status"] == selected_status]

    st.dataframe(display_df, use_container_width=True, hide_index=True)


def render_branch_analysis(filtered_df: pd.DataFrame, min_cgpa: float) -> None:
    """Section 3: Branch-wise Analysis."""
    render_hero(
        "Branch-wise Placement Analysis",
        "Compare academic departments by average compensation, peak offers, placement rate, and CGPA.",
        [f"Min CGPA >= {min_cgpa:.1f}", f"{filtered_df['Branch'].nunique()} Branches"],
    )

    if filtered_df.empty:
        st.warning("No records match the current Minimum CGPA filter.")
        return

    branch_df = compute_branch_analysis(filtered_df)
    if branch_df.empty:
        st.info("No branch statistics available for the current filter.")
        return

    top_avg_row = branch_df.iloc[0]
    most_offers_row = branch_df.sort_values(by="Total_Offers", ascending=False).iloc[0]
    top_rate_row = branch_df.sort_values(by="Placement_Rate (%)", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Highest Avg Package Branch",
            str(top_avg_row["Branch"]),
            f"Avg: {top_avg_row['Average_Package']:.2f} LPA",
        )
    with c2:
        render_kpi_card(
            "Most Placement Offers",
            str(most_offers_row["Branch"]),
            f"{int(most_offers_row['Total_Offers'])} offers",
        )
    with c3:
        render_kpi_card(
            "Top Placement Rate",
            str(top_rate_row["Branch"]),
            f"{top_rate_row['Placement_Rate (%)']:.1f}% placed",
        )

    st.plotly_chart(plot_branch_avg_package(branch_df), use_container_width=True)
    st.plotly_chart(plot_branch_comparison(branch_df), use_container_width=True)

    st.subheader("Branch-wise Placement Statistics")
    st.dataframe(branch_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Branch Statistics (CSV)",
        data=branch_df.to_csv(index=False).encode("utf-8"),
        file_name="branch_wise_statistics.csv",
        mime="text/csv",
    )


def render_company_analysis(filtered_df: pd.DataFrame, min_cgpa: float) -> None:
    """Section 4: Company-wise Analysis."""
    render_hero(
        "Company-wise Recruiting Analysis",
        "Explore top hiring partners, offer volumes, compensation benchmarks, and branch hiring preferences.",
        [f"Min CGPA >= {min_cgpa:.1f}"],
    )

    company_df = compute_company_analysis(filtered_df)
    if company_df.empty:
        st.warning("No placed company offers match the current Minimum CGPA filter.")
        return

    top_recruiter = company_df.iloc[0]
    highest_paying = company_df.sort_values(by="Highest_Package", ascending=False).iloc[0]
    best_avg = company_df.sort_values(by="Average_Package", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Top Recruiter (Volume)",
            str(top_recruiter["Company"]),
            f"{int(top_recruiter['Offers'])} offers made",
        )
    with c2:
        render_kpi_card(
            "Highest Package Offered",
            str(highest_paying["Company"]),
            f"{highest_paying['Highest_Package']:.2f} LPA",
        )
    with c3:
        render_kpi_card(
            "Best Average Package",
            str(best_avg["Company"]),
            f"Avg: {best_avg['Average_Package']:.2f} LPA",
        )

    max_companies = len(company_df)
    if max_companies > 3:
        top_n = st.slider(
            "Number of Top Companies to Display in Charts",
            min_value=3,
            max_value=max_companies,
            value=min(10, max_companies),
        )
    else:
        top_n = max_companies

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_company_offers(company_df, top_n=top_n), use_container_width=True)
    with col2:
        st.plotly_chart(plot_company_packages(company_df, top_n=top_n), use_container_width=True)

    st.subheader("Company-wise Placement Statistics")
    search_term = st.text_input("Search Company Name", placeholder="Type a company name...")
    filtered_company_df = company_df
    if search_term.strip():
        filtered_company_df = company_df[
            company_df["Company"].str.contains(search_term.strip(), case=False, na=False)
        ]

    st.dataframe(filtered_company_df, use_container_width=True, hide_index=True)

    placed_df = get_placed_records(filtered_df)
    selected_company = st.selectbox(
        "Inspect Individual Offers for Company",
        options=company_df["Company"].tolist(),
    )
    if selected_company:
        company_offers = placed_df[placed_df["Company"] == selected_company].sort_values(
            by="Package", ascending=False
        )
        st.dataframe(company_offers, use_container_width=True, hide_index=True)


def render_cgpa_analysis(filtered_df: pd.DataFrame, min_cgpa: float) -> None:
    """Section 5: CGPA vs Package Analysis."""
    render_hero(
        "CGPA vs Package Trend Analysis",
        "Analyze how academic CGPA correlates with placement packages and compare performance across CGPA brackets.",
        [f"Min CGPA >= {min_cgpa:.1f}", f"{len(filtered_df)} Students"],
    )

    if filtered_df.empty:
        st.warning("No records match the current Minimum CGPA filter.")
        return

    summary, band_df = compute_cgpa_summary(filtered_df)
    placed_df = get_placed_records(filtered_df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Mean CGPA", f"{summary['mean_cgpa']:.2f}", "Average across filtered students")
    with c2:
        render_kpi_card("Median CGPA", f"{summary['median_cgpa']:.2f}", "50th percentile CGPA")
    with c3:
        render_kpi_card(
            "CGPA Range",
            f"{summary['min_cgpa']:.2f} – {summary['max_cgpa']:.2f}",
            "Observed min to max",
        )
    with c4:
        corr_display = f"{summary['correlation']:.3f}" if summary["correlation"] is not None else "N/A"
        corr_note = "Pearson correlation (r)" if summary["correlation"] is not None else "Insufficient variation"
        render_kpi_card("CGPA–Package Corr.", corr_display, corr_note)

    show_trend = st.checkbox("Show Linear Trendline on Scatter Plot", value=True)
    if placed_df.empty:
        st.info("No placed offers match the current filter to plot CGPA vs Package.")
    else:
        st.plotly_chart(
            plot_cgpa_vs_package(placed_df, show_trendline=show_trend),
            use_container_width=True,
        )

    st.subheader("Placement Performance by CGPA Bracket")
    if not band_df.empty:
        st.dataframe(band_df, use_container_width=True, hide_index=True)


def render_package_prediction(filtered_df: pd.DataFrame, min_cgpa: float) -> None:
    """Section 6: Machine Learning Package Prediction (Scikit-learn Linear Regression)."""
    render_hero(
        "ML Package Prediction",
        "Estimate expected compensation from CGPA using a Scikit-learn Linear Regression model trained on placement data.",
        ["Model: Linear Regression", f"Active Data: Min CGPA >= {min_cgpa:.1f}"],
    )

    test_pct = st.slider(
        "Test Split Percentage (%)",
        min_value=15,
        max_value=35,
        value=20,
        step=5,
        help="Portion of placed records held out to evaluate MAE and R² accuracy.",
    )

    model_result = train_package_model(filtered_df, test_size=test_pct / 100.0)
    if not model_result.success:
        st.error(model_result.error_message)
        st.info(
            "Tip: If you applied a high Minimum CGPA filter in the sidebar, lower it or upload a larger CSV dataset."
        )
        return

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Mean Absolute Error",
            f"{model_result.mae:.2f} LPA",
            "Avg error on test set",
        )
    with m2:
        render_kpi_card(
            "R² Score",
            f"{model_result.r2:.3f}",
            "Variance explained by CGPA",
        )
    with m3:
        render_kpi_card(
            "Training Samples",
            f"{model_result.train_count}",
            "Placed records used to fit",
        )
    with m4:
        render_kpi_card(
            "Testing Samples",
            f"{model_result.test_count}",
            f"CGPA range: {model_result.cgpa_min:.2f}–{model_result.cgpa_max:.2f}",
        )

    st.subheader("Interactive Package Estimator")
    pred_col1, pred_col2 = st.columns([1.2, 1.8])
    with pred_col1:
        default_cgpa = round(
            min(max(8.0, model_result.cgpa_min), model_result.cgpa_max), 2
        )
        user_cgpa = st.number_input(
            "Enter Student CGPA (0.00 – 10.00)",
            min_value=0.0,
            max_value=10.0,
            value=default_cgpa,
            step=0.05,
            format="%.2f",
        )
        predict_clicked = st.button("Estimate Package", type="primary")

    with pred_col2:
        # Compute live estimate and also support explicit button interaction
        try:
            prediction = predict_package_for_cgpa(model_result, user_cgpa)
            status_text = (
                f"Estimated based on {model_result.train_count} historical offers "
                f"(typical error ±{prediction['mae']:.2f} LPA)."
            )
            if predict_clicked:
                status_text = "Estimate updated! " + status_text

            st.markdown(
                f"""
                <div class="prediction-result-card">
                    <div class="pred-title">Estimated Package for CGPA {prediction['cgpa']:.2f}</div>
                    <div class="pred-amount">{prediction['estimated_package']:.2f} LPA</div>
                    <div class="pred-note">{html.escape(status_text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if prediction["out_of_training_range"]:
                st.warning(
                    f"Entered CGPA ({prediction['cgpa']:.2f}) is outside the observed training range "
                    f"({model_result.cgpa_min:.2f} – {model_result.cgpa_max:.2f}). Extrapolated predictions may be less reliable."
                )
            if prediction["was_clamped"]:
                st.info("Negative linear extrapolation was clamped to 0.00 LPA.")
        except ValueError as exc:
            st.error(f"Invalid CGPA Input: {exc}")

    st.info(
        "**Important Disclaimer:** Predicted packages are statistical estimates derived solely from historical CGPA-to-package patterns. "
        "They are **not guaranteed offers**. Actual placement packages depend on technical interviews, domain skills, branch demand, company hiring tiers, and market conditions."
    )

    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        st.plotly_chart(
            plot_actual_vs_predicted(
                model_result.comparison_df,
                slope=model_result.slope,
                intercept=model_result.intercept,
            ),
            use_container_width=True,
        )
    with chart_c2:
        st.plotly_chart(
            plot_regression_fit(
                model_result.all_placed_df,
                model_result.comparison_df,
                slope=model_result.slope,
                intercept=model_result.intercept,
            ),
            use_container_width=True,
        )

    st.subheader("Actual vs Predicted Package Comparison (Test Set)")
    st.dataframe(model_result.comparison_df, use_container_width=True, hide_index=True)


def render_about_project() -> None:
    """Section 7: Project Documentation & Architecture."""
    render_hero(
        "About Placement Data Insights",
        "A modular Python & Streamlit analytics suite built for college placement cells, coordinators, and students.",
        ["100% Streamlit UI", "Pandas • Plotly • Scikit-learn"],
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="glass-panel">
                <h3>Project Purpose</h3>
                <p>College placement cells maintain historical placement spreadsheets but often lack fast, interactive tools to uncover hiring patterns. <strong>Placement Data Insights</strong> transforms raw CSV placement logs into actionable visual intelligence and data-driven package estimates.</p>
                <h4>Core Capabilities</h4>
                <ul>
                    <li><strong>Automated CSV Validation:</strong> Schema checks, numeric coercion, missing-value handling, and deduplication.</li>
                    <li><strong>Branch &amp; Company Intelligence:</strong> Compare department packages, placement rates, and top recruiting partners.</li>
                    <li><strong>Dynamic CGPA Filtering:</strong> Instant sidebar slider updating every chart and KPI.</li>
                    <li><strong>ML Package Estimation:</strong> Scikit-learn Linear Regression with MAE, R², and Actual vs Predicted evaluation.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="glass-panel">
                <h3>Technology Stack &amp; Architecture</h3>
                <ul>
                    <li><strong>Interface:</strong> Streamlit (with custom Navy Blue &amp; White CSS)</li>
                    <li><strong>Data Processing:</strong> Pandas &amp; NumPy (<code>modules/data_processing.py</code>)</li>
                    <li><strong>Analytics Engine:</strong> <code>modules/analysis.py</code></li>
                    <li><strong>Machine Learning:</strong> Scikit-learn (<code>modules/prediction.py</code>)</li>
                    <li><strong>Visualizations:</strong> Plotly (<code>modules/visualizations.py</code>)</li>
                </ul>
                <h4>Expected CSV Format</h4>
                <p>Upload any CSV containing the columns <code>Branch</code>, <code>CGPA</code>, <code>Company</code>, and <code>Package</code> (in LPA). The bundled <code>sample_placement.csv</code> contains clearly labelled demonstration records for exploration.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Application entrypoint."""
    st.set_page_config(
        page_title="Placement Data Insights",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    inject_interactive_animations()
    initialize_session_state()

    if "startup_error" in st.session_state:
        st.error(f"Startup warning: {st.session_state['startup_error']}")

    active_df: pd.DataFrame = st.session_state["active_df"]
    selected_section, min_cgpa, filtered_df = render_sidebar(active_df)

    if selected_section == "Dashboard Overview":
        render_dashboard_overview(filtered_df, min_cgpa)
    elif selected_section == "Upload Placement Data":
        render_upload_section(active_df)
    elif selected_section == "Branch-wise Analysis":
        render_branch_analysis(filtered_df, min_cgpa)
    elif selected_section == "Company-wise Analysis":
        render_company_analysis(filtered_df, min_cgpa)
    elif selected_section == "CGPA Analysis":
        render_cgpa_analysis(filtered_df, min_cgpa)
    elif selected_section == "Package Prediction":
        render_package_prediction(filtered_df, min_cgpa)
    elif selected_section == "About Project":
        render_about_project()


if __name__ == "__main__":
    main()
