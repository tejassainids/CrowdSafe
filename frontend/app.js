const API_URL =
    "https://crowdsafe-api.onrender.com/api/live-state";

const HISTORY_LIMIT = 90;
const REFRESH_MS = 2000;

let cachedData = null;

const chartState = {
    crowd: [],
    risk: []
};


function qs(id) {
    return document.getElementById(id);
}


function fmt(value, digits = 2) {
    if (
        value === null ||
        value === undefined ||
        Number.isNaN(Number(value))
    ) {
        return "—";
    }

    return Number(value).toFixed(digits);
}


function riskKey(value) {
    return String(value || "")
        .toLowerCase();
}


function riskChip(element, value) {
    if (!element) {
        return;
    }

    const risk =
        String(value || "NORMAL")
            .toUpperCase();

    element.textContent = risk;

    element.classList.remove(
        "low",
        "medium",
        "high",
        "critical",
        "neutral"
    );

    const key =
        riskKey(risk);

    if (
        ["low", "medium", "high", "critical"]
            .includes(key)
    ) {
        element.classList.add(key);
    } else {
        element.classList.add("neutral");
    }
}


function worstZone(data) {
    const zones =
        data?.zones || {};

    const entries =
        Object.entries(zones);

    if (!entries.length) {
        return null;
    }

    const scores = {
        LOW: 1,
        MEDIUM: 2,
        MODERATE: 2,
        HIGH: 3,
        CRITICAL: 4
    };

    return entries.reduce(
        (best, current) => {

            const currentRisk =
                String(
                    current[1]?.risk || "LOW"
                ).toUpperCase();

            const bestRisk =
                String(
                    best[1]?.risk || "LOW"
                ).toUpperCase();

            return (
                scores[currentRisk] || 0
            ) >
            (
                scores[bestRisk] || 0
            )
                ? current
                : best;
        }
    );
}


function updateZone(letter, zone) {
    if (!zone) {
        return;
    }

    const risk =
        String(
            zone.risk || ""
        ).toUpperCase();

    const card =
        qs(`zone${letter}`);

    const chip =
        qs(`zoneRisk${letter}`);

    if (card) {
        card.style.borderTopColor =
            ({
                LOW: "#16a34a",
                MEDIUM: "#d97706",
                MODERATE: "#d97706",
                HIGH: "#dc2626",
                CRITICAL: "#991b1b"
            }[risk] || "#d1d5db");
    }

    if (chip) {
        riskChip(
            chip,
            risk
        );
    }

    if (qs(`zonePeople${letter}`)) {
        qs(`zonePeople${letter}`).textContent =
            zone.people_count ??
            zone.cctv_people ??
            "—";
    }

    if (qs(`zoneDensity${letter}`)) {
        qs(`zoneDensity${letter}`).textContent =
            fmt(zone.density);
    }

    if (qs(`zoneTrend${letter}`)) {
        qs(`zoneTrend${letter}`).textContent =
            zone.trend ||
            "—";
    }

    if (qs(`riskAnalysis${letter}`)) {
        riskChip(
            qs(`riskAnalysis${letter}`),
            risk
        );
    }
}


function renderInterventions(interventions, targetId) {
    const container =
        qs(targetId);

    if (!container) {
        return;
    }

    container.innerHTML = "";

    if (
        !Array.isArray(interventions) ||
        interventions.length === 0
    ) {
        container.innerHTML = `
            <div class="action-item rounded-xl border border-outline-variant bg-surface-container p-4">
                <p class="text-body-data font-body-data text-on-surface font-semibold">
                    No active recommendations.
                </p>

                <p class="text-xs text-on-surface-variant mt-1">
                    CrowdSafe is continuing to monitor the situation.
                </p>
            </div>
        `;

        return;
    }

    interventions
        .slice(0, 6)
        .forEach(
            (item, index) => {

                const action =
                    item?.action ||
                    item?.message ||
                    "Monitor affected area";

                const priority =
                    item?.priority ||
                    "MEDIUM";

                const reason =
                    item?.reason ||
                    "";

                const zone =
                    item?.zone ||
                    "";

                const icon =
                    index === 0
                        ? "visibility"
                        : index === 1
                            ? "alt_route"
                            : "shield";

                const card =
                    document.createElement("div");

                card.className =
                    "action-item rounded-xl border border-outline-variant bg-surface-container p-4";

                card.innerHTML = `
                    <div class="flex items-start gap-3">

                        <div class="w-8 h-8 rounded-lg bg-white border border-outline-variant flex items-center justify-center text-primary flex-shrink-0">

                            <span class="material-symbols-outlined text-[18px]">
                                ${icon}
                            </span>

                        </div>

                        <div class="flex-1 min-w-0">

                            <p class="text-body-data font-body-data font-semibold text-on-surface">
                                ${escapeHtml(action)}
                            </p>

                            <p class="text-label-caps font-label-caps text-data-mono mt-2">
                                PRIORITY:
                                ${escapeHtml(
                                    String(priority).toUpperCase()
                                )}
                                ${
                                    zone
                                        ? ` • ${escapeHtml(String(zone))}`
                                        : ""
                                }
                            </p>

                            ${
                                reason
                                    ? `
                                        <p class="text-xs text-on-surface-variant mt-2">
                                            ${escapeHtml(reason)}
                                        </p>
                                      `
                                    : ""
                            }

                        </div>

                    </div>
                `;

                container.appendChild(card);
            }
        );
}


function drawSimpleChart(
    canvas,
    crowd,
    risk
) {
    if (!canvas) {
        return;
    }

    const ctx =
        canvas.getContext("2d");

    if (!ctx) {
        return;
    }

    const dpr =
        window.devicePixelRatio || 1;

    const width =
        canvas.clientWidth || 600;

    const height =
        canvas.clientHeight || 280;

    canvas.width =
        width * dpr;

    canvas.height =
        height * dpr;

    ctx.setTransform(
        dpr,
        0,
        0,
        dpr,
        0,
        0
    );

    ctx.clearRect(
        0,
        0,
        width,
        height
    );

    ctx.strokeStyle =
        "#eef0f2";

    ctx.lineWidth = 1;

    for (
        let i = 1;
        i < 5;
        i++
    ) {
        const y =
            i * height / 5;

        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
    }

    function drawLine(
        values,
        color,
        scaleMax
    ) {
        if (
            !Array.isArray(values) ||
            values.length < 2
        ) {
            return;
        }

        ctx.strokeStyle =
            color;

        ctx.lineWidth =
            2.5;

        ctx.beginPath();

        values.forEach(
            (value, index) => {

                const x =
                    index *
                    (width - 20) /
                    Math.max(
                        1,
                        values.length - 1
                    ) +
                    10;

                const numeric =
                    Number(value) || 0;

                const y =
                    height -
                    10 -
                    (
                        Math.max(
                            0,
                            Math.min(
                                scaleMax,
                                numeric
                            )
                        ) /
                        scaleMax
                    ) *
                    (height - 20);

                if (index === 0) {
                    ctx.moveTo(
                        x,
                        y
                    );
                } else {
                    ctx.lineTo(
                        x,
                        y
                    );
                }
            }
        );

        ctx.stroke();
    }

    const crowdMax =
        Math.max(
            10,
            ...crowd.map(Number)
        );

    drawLine(
        crowd,
        "#4f46e5",
        crowdMax
    );

    drawLine(
        risk,
        "#dc2626",
        4
    );
}


function updateLive(data) {
    cachedData =
        data;

    const overall =
        data?.overall || {};

    const currentRisk =
        String(
            overall.risk || "—"
        ).toUpperCase();


    // Overall
    if (qs("overallRisk")) {
        riskChip(
            qs("overallRisk"),
            currentRisk
        );
    }

    if (qs("bigRisk")) {
        qs("bigRisk").textContent =
            currentRisk;

        qs("bigRisk").className =
            `big-risk ${
                riskKey(currentRisk) === "low"
                    ? ""
                    : riskKey(currentRisk)
            }`;
    }

    if (qs("overallPeople")) {
        qs("overallPeople").textContent =
            overall.total_people ??
            "—";
    }

    if (qs("overallSpeed")) {
        qs("overallSpeed").textContent =
            fmt(
                overall.average_speed
            );
    }

    if (qs("overallTrend")) {
        qs("overallTrend").textContent =
            `Trend ${
                overall.trend ||
                "—"
            }`;
    }


    // Worst zone
    const worst =
        worstZone(data);

    if (qs("worstZone")) {
        qs("worstZone").textContent =
            worst
                ? String(worst[0])
                    .replaceAll("_", " ")
                    .toUpperCase()
                : "—";
    }


    // Individual zones
    ["A", "B", "C"].forEach(
        letter => {

            updateZone(
                letter,
                data?.zones?.[
                    `zone_${letter.toLowerCase()}`
                ]
            );
        }
    );


    // Alert
    const alert =
        data?.alert || {};

    const active =
        Boolean(
            alert.active
        );

    if (qs("alertBadge")) {
        riskChip(
            qs("alertBadge"),
            active
                ? (
                    alert.level ||
                    "HIGH"
                )
                : "NORMAL"
        );
    }

    if (qs("alertText")) {
        qs("alertText").textContent =
            active
                ? (
                    alert.message ||
                    "Unusual crowd condition detected"
                )
                : "No active incident. Monitoring continues.";
    }

    if (qs("alertMeta")) {
        qs("alertMeta").textContent =
            active
                ? `${String(
                    alert.level ||
                    "HIGH"
                  ).toUpperCase()} • ${
                    alert.zone ||
                    "Unknown zone"
                  }${
                    alert.remaining_seconds != null
                        ? ` • ${
                            Number(
                                alert.remaining_seconds
                            ).toFixed(1)
                          }s`
                        : ""
                  }`
                : "Monitoring normally.";
    }

    if (qs("alertShort")) {
        qs("alertShort").textContent =
            active
                ? String(
                    alert.level ||
                    "HIGH"
                  ).toUpperCase()
                : "None";
    }


    // Interventions
    const interventions =
        Array.isArray(
            data?.interventions
        )
            ? data.interventions
            : [];

    renderInterventions(
        interventions,
        "liveRecommendations"
    );

    renderInterventions(
        interventions,
        "responseActions"
    );


    // Prediction
    const prediction =
        data?.prediction || {};

    if (qs("warningLevel")) {
        riskChip(
            qs("warningLevel"),
            prediction.warning_level ||
            "—"
        );
    }

    if (qs("predictionTrend")) {
        qs("predictionTrend").textContent =
            prediction.trend ||
            "—";
    }

    if (qs("predictionText")) {
        qs("predictionText").textContent =
            prediction.prediction ||
            "—";
    }

    if (qs("timeToCritical")) {
        qs("timeToCritical").textContent =
            prediction.time_to_critical_minutes == null
                ? "—"
                : `${Number(
                    prediction.time_to_critical_minutes
                  ).toFixed(1)} min`;
    }


    // Worst-zone analysis
    if (worst) {

        const zone =
            worst[1];

        if (qs("analysisZoneRisk")) {
            riskChip(
                qs("analysisZoneRisk"),
                zone.risk
            );
        }

        if (qs("analysisDensity")) {
            qs("analysisDensity").textContent =
                fmt(
                    zone.density
                );
        }

        if (qs("analysisSpeed")) {
            qs("analysisSpeed").textContent =
                fmt(
                    zone.average_speed
                );
        }

        if (qs("analysisSpeedChange")) {
            qs("analysisSpeedChange").textContent =
                zone.speed_change == null
                    ? "—"
                    : `${fmt(
                        zone.speed_change
                    )}%`;
        }

        if (qs("analysisFlow")) {
            qs("analysisFlow").textContent =
                zone.flow?.flow_intensity ||
                "—";
        }

        if (qs("analysisOpposing")) {
            qs("analysisOpposing").textContent =
                zone.flow?.opposing_flow
                    ? "DETECTED"
                    : "NO";
        }

        if (qs("analysisBottleneck")) {
            qs("analysisBottleneck").textContent =
                zone.flow?.bottleneck
                    ? "DETECTED"
                    : "NO";
        }

        if (qs("reasons")) {

            qs("reasons").innerHTML =
                Array.isArray(
                    zone.reasons
                ) &&
                zone.reasons.length
                    ? zone.reasons
                        .map(
                            reason =>
                                `<div class="reason">${escapeHtml(reason)}</div>`
                        )
                        .join("")
                    : `<p class="muted">
                        No specific risk reasons reported.
                      </p>`;
        }
    }


    // Fusion
    const fusion =
        data?.fusion || {};

    if (qs("fusionCCTV")) {
        qs("fusionCCTV").textContent =
            fmt(
                fusion.cctv
            );
    }

    if (qs("fusionCellular")) {
        qs("fusionCellular").textContent =
            fmt(
                fusion.cellular
            );
    }

    if (qs("fusionWifi")) {
        qs("fusionWifi").textContent =
            fmt(
                fusion.wifi_ble
            );
    }

    if (qs("fusionFused")) {
        qs("fusionFused").textContent =
            fmt(
                fusion.fused_people
            );
    }

    if (qs("fusionConfidence")) {
        qs("fusionConfidence").textContent =
            fusion.confidence == null
                ? "—"
                : `${fusion.confidence}%`;
    }


    // Historical analytics
    const analytics =
        data?.analytics || {};

    chartState.crowd =
        Array.isArray(
            analytics.crowd_history
        )
            ? analytics.crowd_history.slice(
                -HISTORY_LIMIT
            )
            : [];

    chartState.risk =
        Array.isArray(
            analytics.risk_history
        )
            ? analytics.risk_history.slice(
                -HISTORY_LIMIT
            )
            : [];

    if (qs("trendCanvas")) {
        drawSimpleChart(
            qs("trendCanvas"),
            chartState.crowd,
            chartState.risk
        );
    }

    if (qs("chartCount")) {
        qs("chartCount").textContent =
            `${chartState.crowd.length} points`;
    }


    // Analysis-page compatibility
    if (qs("analysisAlert")) {
        qs("analysisAlert").textContent =
            active
                ? (
                    alert.message ||
                    "Unusual crowd condition detected"
                )
                : "No active alert";
    }

    if (qs("analysisAlertMeta")) {
        qs("analysisAlertMeta").textContent =
            active
                ? `${String(
                    alert.level ||
                    "HIGH"
                  ).toUpperCase()} • ${
                    alert.zone ||
                    "Unknown zone"
                  }`
                : "Monitoring normally.";
    }


    // Response-page compatibility
    if (qs("responseAlert")) {
        qs("responseAlert").textContent =
            active
                ? (
                    alert.message ||
                    "Unusual crowd condition detected"
                )
                : "No active alert";
    }

    if (qs("responseAlertMeta")) {
        qs("responseAlertMeta").textContent =
            active
                ? `${String(
                    alert.level ||
                    "HIGH"
                  ).toUpperCase()} • ${
                    alert.zone ||
                    "Unknown zone"
                  }`
                : "Monitoring normally.";
    }

    if (qs("responseBadge")) {
        riskChip(
            qs("responseBadge"),
            active
                ? (
                    alert.level ||
                    "HIGH"
                )
                : "NORMAL"
        );
    }
}


async function poll() {
    try {

        const response =
            await fetch(
                API_URL,
                {
                    cache: "no-store"
                }
            );

        if (!response.ok) {
            throw new Error(
                `HTTP ${response.status}`
            );
        }

        const data =
            await response.json();

        updateLive(
            data
        );

        if (qs("systemDot")) {
            qs("systemDot").classList.remove(
                "offline"
            );

            qs("systemDot").classList.add(
                "online"
            );
        }

        if (qs("systemStatus")) {
            qs("systemStatus").textContent =
                "ONLINE";
        }

        if (qs("lastUpdate")) {
            qs("lastUpdate").textContent =
                data?.system?.last_update
                    ? `Updated ${data.system.last_update}`
                    : "Updated";
        }

    } catch (error) {

        console.error(
            "CrowdSafe API error:",
            error
        );

        if (qs("systemDot")) {
            qs("systemDot").classList.remove(
                "online"
            );

            qs("systemDot").classList.add(
                "offline"
            );
        }

        if (qs("systemStatus")) {
            qs("systemStatus").textContent =
                "OFFLINE";
        }
    }
}


function escapeHtml(value) {
    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}


document.addEventListener(
    "DOMContentLoaded",
    () => {

        poll();

        setInterval(
            poll,
            REFRESH_MS
        );

        window.addEventListener(
            "resize",
            () => {

                if (qs("trendCanvas")) {
                    drawSimpleChart(
                        qs("trendCanvas"),
                        chartState.crowd,
                        chartState.risk
                    );
                }
            }
        );
    }
);