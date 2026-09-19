/* =============================================================================
   FILE   : src/visualizer/js/charts.js
   PURPOSE: Draw the page's charts as inline SVG, with no library and no network.
   NOTE   : Reads the globals TRAINING_DATA and GRADIENT_DATA, which the
            <script src="data/..."> tags define. Regenerate those with
            "python -m src.visualizer.build_data".
   ========================================================================== */

"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";

// Drawing box in SVG user units. The <svg> scales to its container through
// viewBox, so these are proportions, not pixels on screen.
const BOX = { w: 920, h: 320 };
const PAD = { top: 18, right: 22, bottom: 46, left: 66 };

const PLOT = {
    w: BOX.w - PAD.left - PAD.right,
    h: BOX.h - PAD.top - PAD.bottom,
};

const TICK_COUNT = 5;

let chosenRun = 0;


/** Make one SVG element and set its attributes in a single call. */
function make(tag, attributes) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const name in attributes) {
        node.setAttribute(name, attributes[name]);
    }
    return node;
}

/** Build a value -> pixel mapper for one axis. */
function scale(lowValue, highValue, lowPixel, highPixel) {
    const span = highValue - lowValue || 1;
    return (value) =>
        lowPixel + ((value - lowValue) / span) * (highPixel - lowPixel);
}

/** Round a domain outward to friendly numbers so the ticks read well. */
function niceDomain(lowValue, highValue) {
    if (lowValue === highValue) return [lowValue - 1, highValue + 1];
    const step = Math.pow(10, Math.floor(Math.log10(highValue - lowValue)) - 1);
    return [
        Math.floor(lowValue / step) * step,
        Math.ceil(highValue / step) * step,
    ];
}

/** Evenly spaced tick values across a domain. */
function ticksFor(lowValue, highValue, count = TICK_COUNT) {
    const out = [];
    for (let i = 0; i <= count; i += 1) {
        out.push(lowValue + ((highValue - lowValue) * i) / count);
    }
    return out;
}

/** Trim trailing zeros so axis labels stay short. */
function short(value) {
    if (Math.abs(value) >= 1000) return Math.round(value).toString();
    if (Math.abs(value) >= 10) return value.toFixed(1).replace(/\.0$/, "");
    return value.toFixed(2).replace(/0$/, "").replace(/\.$/, "");
}


/**
 * Draw the shared frame: gridlines, both axis lines, tick labels and the two
 * axis titles. Returns the <g> everything else draws into.
 */
function drawFrame(svg, xDomain, yDomain, xTitle, yTitle) {
    const inner = make("g", { transform: `translate(${PAD.left},${PAD.top})` });

    const x = scale(xDomain[0], xDomain[1], 0, PLOT.w);
    const y = scale(yDomain[0], yDomain[1], PLOT.h, 0);

    for (const value of ticksFor(yDomain[0], yDomain[1])) {
        const at = y(value);
        inner.appendChild(
            make("line", { class: "grid-line", x1: 0, x2: PLOT.w, y1: at, y2: at })
        );
        const label = make("text", {
            class: "tick-text", x: -10, y: at,
            "text-anchor": "end", "dominant-baseline": "middle",
        });
        label.textContent = short(value);
        inner.appendChild(label);
    }

    for (const value of ticksFor(xDomain[0], xDomain[1])) {
        const label = make("text", {
            class: "tick-text", x: x(value), y: PLOT.h + 20,
            "text-anchor": "middle",
        });
        label.textContent = short(value);
        inner.appendChild(label);
    }

    inner.appendChild(make("line", {
        class: "axis-line", x1: 0, x2: PLOT.w, y1: PLOT.h, y2: PLOT.h,
    }));
    inner.appendChild(make("line", {
        class: "axis-line", x1: 0, x2: 0, y1: 0, y2: PLOT.h,
    }));

    const xLabel = make("text", {
        class: "axis-title", x: PLOT.w / 2, y: PLOT.h + 41,
        "text-anchor": "middle",
    });
    xLabel.textContent = xTitle;
    inner.appendChild(xLabel);

    const yLabel = make("text", {
        class: "axis-title",
        transform: `translate(${-PAD.left + 15},${PLOT.h / 2}) rotate(-90)`,
        "text-anchor": "middle",
    });
    yLabel.textContent = yTitle;
    inner.appendChild(yLabel);

    svg.appendChild(inner);
    return { inner, x, y };
}


/** Clear a card's old plot, then create a fresh <svg> and its tooltip. */
function newPlot(cardId) {
    const card = document.getElementById(cardId);
    card.querySelectorAll(".plot, .tip").forEach((old) => old.remove());

    const svg = make("svg", {
        class: "plot",
        viewBox: `0 0 ${BOX.w} ${BOX.h}`,
        preserveAspectRatio: "xMidYMid meet",
        role: "img",
    });
    card.insertBefore(svg, card.querySelector("details"));

    const tip = document.createElement("div");
    tip.className = "tip";
    card.appendChild(tip);

    return { card, svg, tip };
}


/** Place the tooltip near the pointer, kept inside the card. */
function moveTip(card, tip, event) {
    const box = card.getBoundingClientRect();
    let left = event.clientX - box.left + 14;
    if (left + tip.offsetWidth > box.width - 8) {
        left = event.clientX - box.left - tip.offsetWidth - 14;
    }
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${event.clientY - box.top + 14}px`;
}


/** A single-series line chart with a crosshair snapping to the nearest point. */
function lineChart(cardId, rows, xKey, yKey, xTitle, yTitle, describe) {
    const points = rows.filter((row) => row[yKey] !== null);
    const card = document.getElementById(cardId);

    card.querySelectorAll(".empty").forEach((old) => old.remove());

    if (points.length === 0) {
        card.querySelectorAll(".plot, .tip").forEach((old) => old.remove());
        const note = document.createElement("p");
        note.className = "sub empty";
        note.textContent = "This run recorded no value for that measure.";
        card.insertBefore(note, card.querySelector("details"));
        return;
    }

    const { card: host, svg, tip } = newPlot(cardId);

    const xDomain = [points[0][xKey], points[points.length - 1][xKey]];
    const values = points.map((row) => row[yKey]);
    const yDomain = niceDomain(Math.min(...values, 0), Math.max(...values));
    const { inner, x, y } = drawFrame(svg, xDomain, yDomain, xTitle, yTitle);

    const path = points
        .map((row, i) => `${i === 0 ? "M" : "L"}${x(row[xKey])},${y(row[yKey])}`)
        .join("");
    inner.appendChild(make("path", { class: "series-line", d: path }));

    const crosshair = make("line", {
        class: "crosshair", y1: 0, y2: PLOT.h, opacity: 0,
    });
    const marker = make("circle", { class: "hover-dot", r: 5, opacity: 0 });
    inner.appendChild(crosshair);
    inner.appendChild(marker);

    const overlay = make("rect", {
        x: 0, y: 0, width: PLOT.w, height: PLOT.h, fill: "transparent",
    });
    inner.appendChild(overlay);

    overlay.addEventListener("mousemove", (event) => {
        const bounds = svg.getBoundingClientRect();
        const insideX =
            (event.clientX - bounds.left) * (BOX.w / bounds.width) - PAD.left;

        let nearest = points[0];
        let best = Infinity;
        for (const row of points) {
            const gap = Math.abs(x(row[xKey]) - insideX);
            if (gap < best) {
                best = gap;
                nearest = row;
            }
        }

        const atX = x(nearest[xKey]);
        crosshair.setAttribute("x1", atX);
        crosshair.setAttribute("x2", atX);
        crosshair.setAttribute("opacity", 1);
        marker.setAttribute("cx", atX);
        marker.setAttribute("cy", y(nearest[yKey]));
        marker.setAttribute("opacity", 1);

        tip.innerHTML = describe(nearest);
        tip.classList.add("on");
        moveTip(host, tip, event);
    });

    overlay.addEventListener("mouseleave", () => {
        crosshair.setAttribute("opacity", 0);
        marker.setAttribute("opacity", 0);
        tip.classList.remove("on");
    });
}


/**
 * Analytical against numerical gradient, with the line the points would sit on
 * if the two agreed perfectly.
 */
function scatterChart(cardId, rows) {
    if (rows.length === 0) return;

    const { card, svg, tip } = newPlot(cardId);

    const spread = rows.flatMap((row) => [row.analytical, row.numerical]);
    const limit = Math.max(...spread.map(Math.abs));
    const domain = niceDomain(-limit, limit);

    const { inner, x, y } = drawFrame(
        svg, domain, domain,
        "analytical gradient (backward pass)", "numerical (nudged)"
    );

    inner.appendChild(make("path", {
        class: "reference-line",
        d: `M${x(domain[0])},${y(domain[0])}L${x(domain[1])},${y(domain[1])}`,
    }));

    const legend = make("text", {
        class: "axis-title", x: 6, y: 12, "text-anchor": "start",
    });
    legend.textContent = "dashed line = perfect agreement";
    inner.appendChild(legend);

    for (const row of rows) {
        const dot = make("circle", {
            class: "series-dot", cx: x(row.analytical), cy: y(row.numerical), r: 5,
        });
        inner.appendChild(dot);

        dot.addEventListener("mouseenter", (event) => {
            dot.setAttribute("r", 7);
            tip.innerHTML =
                `<b>${row.array}</b><br>` +
                `<span class="k">analytical</span> <span class="n">${row.analytical.toFixed(6)}</span><br>` +
                `<span class="k">numerical</span> <span class="n">${row.numerical.toFixed(6)}</span><br>` +
                `<span class="k">absolute gap</span> <span class="n">${row.absolute.toFixed(5)}</span>`;
            tip.classList.add("on");
            moveTip(card, tip, event);
        });
        dot.addEventListener("mousemove", (event) => moveTip(card, tip, event));
        dot.addEventListener("mouseleave", () => {
            dot.setAttribute("r", 5);
            tip.classList.remove("on");
        });
    }
}


/** Fill one <tbody> from rows, using a function returning each row's cells. */
function fillTable(tbodyId, rows, cells) {
    document.getElementById(tbodyId).innerHTML =
        rows.map((row) => `<tr>${cells(row)}</tr>`).join("");
}


/** Headline numbers, taken across every run rather than from one. */
function fillTiles(runs, gradients) {
    const pictures = runs.reduce((sum, run) => sum + run.pictures, 0);
    const best = runs.reduce((low, run) => Math.min(low, run.lossBest), Infinity);
    const passed = gradients.filter((row) => row.ok).length;

    document.getElementById("t-runs").textContent = runs.length;
    document.getElementById("t-runs-note").textContent =
        `${pictures.toLocaleString()} pictures scored in total`;

    document.getElementById("t-best").textContent = best.toFixed(3);
    document.getElementById("t-best-note").textContent =
        `lowest loss any run reached`;

    const worst = runs.filter((run) => run.lossLast > run.lossFirst);
    document.getElementById("t-diverged").textContent =
        `${worst.length}/${runs.length}`;
    document.getElementById("t-diverged-note").textContent =
        worst.length === 0
            ? "every run ended lower than it started"
            : `run ${worst.map((run) => run.run).join(", ")} ended higher than it started`;

    const gradTile = document.getElementById("t-grad");
    gradTile.textContent = `${passed}/${gradients.length}`;
    gradTile.classList.toggle("good", passed === gradients.length && passed > 0);
    document.getElementById("t-grad-note").textContent =
        passed === gradients.length
            ? "backward pass agrees with measurement"
            : `${gradients.length - passed} disagreed`;
}


/** The row of buttons that picks which run the two line charts show. */
function buildPicker(runs) {
    const picker = document.getElementById("run-picker");

    picker.innerHTML = runs
        .map((run, i) =>
            `<button type="button" data-i="${i}" aria-pressed="${i === chosenRun}">` +
            `Run ${run.run}` +
            `<span class="meta">${run.epochs} epochs · ` +
            `${run.pictures.toLocaleString()} pictures</span></button>`
        )
        .join("");

    picker.querySelectorAll("button").forEach((button) => {
        button.addEventListener("click", () => {
            chosenRun = Number(button.dataset.i);
            picker.querySelectorAll("button").forEach((other) =>
                other.setAttribute("aria-pressed", other === button)
            );
            showRun(runs[chosenRun]);
        });
    });
}


/** Draw both line charts and the loss table for one run. */
function showRun(run) {
    const direction = run.lossLast > run.lossFirst ? "rose" : "fell";

    document.getElementById("loss-sub").textContent =
        `Run ${run.run}: loss ${direction} from ${run.lossFirst} to ` +
        `${run.lossLast} over ${run.pictures.toLocaleString()} pictures ` +
        `(${run.epochs} epochs). Lowest point ${run.lossBest}.`;

    lineChart(
        "card-loss", run.points, "pictures", "loss",
        "pictures trained on", "average loss",
        (row) =>
            `<b>picture ${row.pictures.toLocaleString()}</b>` +
            ` <span class="k">· epoch ${row.epoch}</span><br>` +
            `<span class="k">average loss</span> <span class="n">${row.loss.toFixed(4)}</span><br>` +
            `<span class="k">range</span> <span class="n">${row.lossMin.toFixed(2)} – ${row.lossMax.toFixed(2)}</span>`
    );

    lineChart(
        "card-precision", run.points, "pictures", "precision",
        "pictures trained on", "precision",
        (row) =>
            `<b>picture ${row.pictures.toLocaleString()}</b>` +
            ` <span class="k">· epoch ${row.epoch}</span><br>` +
            `<span class="k">precision</span> <span class="n">${row.precision.toFixed(4)}</span>`
    );

    fillTable("tb-loss", run.points, (row) =>
        `<td>${row.pictures}</td><td>${row.epoch}</td>` +
        `<td>${row.loss.toFixed(4)}</td><td>${row.lossMin.toFixed(4)}</td>` +
        `<td>${row.lossMax.toFixed(4)}</td>` +
        `<td>${row.precision === null ? "–" : row.precision.toFixed(4)}</td>`
    );
}


function start() {
    const runs = typeof TRAINING_DATA === "undefined" ? [] : TRAINING_DATA;
    const gradients = typeof GRADIENT_DATA === "undefined" ? [] : GRADIENT_DATA;

    if (runs.length === 0) {
        document.querySelector(".wrap").insertAdjacentHTML(
            "beforeend",
            "<p>No data. Run <code>python -m src.visualizer.build_data</code> first.</p>"
        );
        return;
    }

    // Open on the run that saw the most pictures: the most informative curve.
    chosenRun = runs.reduce(
        (bestIndex, run, i) =>
            run.pictures > runs[bestIndex].pictures ? i : bestIndex, 0
    );

    fillTiles(runs, gradients);
    buildPicker(runs);
    showRun(runs[chosenRun]);
    scatterChart("card-gradient", gradients);

    fillTable("tb-gradient", gradients, (row) =>
        `<td>${row.array}</td><td>${row.analytical.toFixed(6)}</td>` +
        `<td>${row.numerical.toFixed(6)}</td><td>${row.relative.toExponential(2)}</td>` +
        `<td>${row.absolute.toFixed(5)}</td>` +
        `<td class="${row.ok ? "ok" : "bad"}">${row.ok ? "ok" : "FAIL"}</td>`
    );
}

document.addEventListener("DOMContentLoaded", start);
