/*
 * Front-end for the estimator. No framework, no build step.
 * Loads the dropdown values and stats from the API, validates the form,
 * calls POST /predict and draws the result, range bar and chart.
 */
(function () {
  "use strict";

  // Keep in sync with src/astana_price/config.py (checked by tests/test_schema_consistency.py).
  const CURRENT_YEAR = new Date().getFullYear();
  const LIMITS = {
    total_area_m2: { min: 15, max: 400 },
    kitchen_area_m2: { min: 3, max: 100 },
    rooms: { min: 1, max: 10 },
    floor: { min: 1, max: 60 },
    floors_total: { min: 1, max: 60 },
    year_built: { min: 1950, max: CURRENT_YEAR + 3 },
  };
  const INTEGER_FIELDS = ["rooms", "floor", "floors_total", "year_built"];
  const NUMBER_FIELDS = Object.keys(LIMITS);
  const SELECT_FIELDS = ["district", "building_type", "condition"];

  const DEFAULTS = {
    district: "Есиль", total_area_m2: 65, kitchen_area_m2: 12, rooms: 2, floor: 5,
    floors_total: 9, year_built: 2015, building_type: "monolith", condition: "standard",
    has_parking: false,
  };
  const EXAMPLE = {
    district: "Есиль", total_area_m2: 78.5, kitchen_area_m2: 14, rooms: 3, floor: 7,
    floors_total: 16, year_built: 2020, building_type: "monolith", condition: "renovated",
    has_parking: true,
  };

  const $ = (id) => document.getElementById(id);
  const form = $("estimate-form");
  const formatNumber = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 });
  const formatKzt = (value) => formatNumber.format(Math.round(value));

  let districtStats = [];     // from /stats/districts
  let lastResult = null;      // last prediction, used to redraw the chart on theme change
  let chart = null;           // Chart.js instance

  /* ---------------------------------------------------------------- Theme */

  function effectiveTheme() {
    const explicit = document.documentElement.dataset.theme;
    if (explicit) return explicit;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function toggleTheme() {
    const next = effectiveTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* storage unavailable */ }
    if (lastResult) drawChart(lastResult);  // chart colours come from CSS variables
  }

  /* ------------------------------------------------------- Form read/write */

  function setFormValues(values) {
    Object.entries(values).forEach(([name, value]) => {
      const el = form.elements[name];
      if (!el) return;
      if (el.type === "checkbox") el.checked = Boolean(value);
      else el.value = value;
    });
    clearAllErrors();
  }

  function readForm() {
    const data = {};
    SELECT_FIELDS.forEach((name) => { data[name] = form.elements[name].value; });
    NUMBER_FIELDS.forEach((name) => {
      const raw = form.elements[name].value.trim();
      data[name] = raw === "" ? null : Number(raw);
    });
    data.has_parking = form.elements.has_parking.checked;
    return data;
  }

  /* ----------------------------------------------------------- Validation */

  /** Return a Russian error message for one field, or "" when the value is fine. */
  function validateField(name, data) {
    const value = data[name];
    if (SELECT_FIELDS.includes(name)) return value ? "" : "Выберите значение";
    if (value === null || Number.isNaN(value)) return "Введите число";
    const { min, max } = LIMITS[name];
    if (INTEGER_FIELDS.includes(name) && !Number.isInteger(value)) return "Введите целое число";
    if (value < min || value > max) return `Введите значение от ${min} до ${max}`;
    if (name === "floor" && data.floors_total !== null && value > data.floors_total) {
      return "Этаж не может быть выше этажности дома";
    }
    if (name === "kitchen_area_m2" && data.total_area_m2 !== null && value >= data.total_area_m2) {
      return "Кухня должна быть меньше общей площади";
    }
    return "";
  }

  function showError(name, message) {
    const input = form.elements[name];
    const slot = $(`${name}-error`);
    if (!input || !slot) return;
    slot.textContent = message;
    if (message) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
  }

  function clearAllErrors() {
    [...SELECT_FIELDS, ...NUMBER_FIELDS].forEach((name) => showError(name, ""));
  }

  /** Validate every field; returns the name of the first invalid field or null. */
  function validateAll() {
    const data = readForm();
    let firstInvalid = null;
    [...SELECT_FIELDS, ...NUMBER_FIELDS].forEach((name) => {
      const message = validateField(name, data);
      showError(name, message);
      if (message && !firstInvalid) firstInvalid = name;
    });
    return firstInvalid;
  }

  /* ----------------------------------------------------------- UI states */

  function showState(name) {
    ["empty", "loading", "error", "result"].forEach((s) => { $(`state-${s}`).hidden = s !== name; });
    document.querySelector(".result-card").setAttribute("aria-busy", String(name === "loading"));
  }

  /* ----------------------------------------------------------- API calls */

  async function api(path, options) {
    const response = await fetch(path, options);
    let body = null;
    try { body = await response.json(); } catch (e) { /* non-JSON body */ }
    if (!response.ok) {
      const err = new Error((body && body.error && body.error.message) || `HTTP ${response.status}`);
      err.status = response.status;
      err.details = (body && body.error && body.error.details) || [];
      throw err;
    }
    return body;
  }

  async function submit(event) {
    if (event) event.preventDefault();
    const firstInvalid = validateAll();
    if (firstInvalid) {
      form.elements[firstInvalid].focus();
      return;
    }
    const button = $("submit-button");
    button.disabled = true;
    showState("loading");
    try {
      const payload = readForm();
      const result = await api("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderResult(result, payload);
    } catch (err) {
      renderError(err);
    } finally {
      button.disabled = false;
    }
  }

  function renderError(err) {
    if (err.status === 422 && err.details.length) {
      // Show server-side validation messages next to the fields they belong to.
      err.details.forEach((d) => showError(d.field, d.message));
      $("error-message").textContent = "Проверьте поля формы: сервер отклонил некоторые значения.";
    } else if (err instanceof TypeError) {
      $("error-message").textContent = "Нет соединения с сервером. Проверьте, что сервис запущен, и повторите попытку.";
    } else {
      $("error-message").textContent = "Сервис вернул ошибку. Повторите попытку чуть позже.";
    }
    showState("error");
  }

  /* -------------------------------------------------------------- Result */

  function renderResult(result, payload) {
    $("price-value").textContent = formatKzt(result.price_kzt);
    $("price-per-m2").textContent = formatKzt(result.price_per_m2_kzt);
    $("price-low").textContent = `${formatKzt(result.price_low_kzt)} ₸`;
    $("price-high").textContent = `${formatKzt(result.price_high_kzt)} ₸`;

    // Position of the estimate inside [low, high], clamped for display.
    const span = result.price_high_kzt - result.price_low_kzt;
    const ratio = span > 0 ? (result.price_kzt - result.price_low_kzt) / span : 0.5;
    $("range-marker").style.left = `${Math.min(96, Math.max(4, ratio * 100))}%`;

    lastResult = { perM2: result.price_per_m2_kzt, district: payload.district };
    showState("result");
    drawChart(lastResult);

    // On narrow screens the result sits below the form: bring it into view.
    if (window.matchMedia("(max-width: 899px)").matches) {
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      document.querySelector(".result-card").scrollIntoView({
        behavior: reduce ? "auto" : "smooth",
        block: "start",
      });
    }
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  /** Bar chart: average price per m² by district plus the user's estimate. */
  function drawChart({ perM2, district }) {
    const canvas = $("district-chart");
    if (typeof window.Chart === "undefined" || districtStats.length === 0) {
      canvas.parentElement.hidden = true;
      $("chart-fallback").hidden = false;
      return;
    }
    canvas.parentElement.hidden = false;
    $("chart-fallback").hidden = true;

    // The last label is an array so Chart.js renders it on two lines instead of rotating ticks.
    const labels = [...districtStats.map((d) => d.district), ["Ваша", "квартира"]];
    const values = [...districtStats.map((d) => d.avg_price_per_m2_kzt), perM2];
    const accent = cssVar("--accent");
    const muted = cssVar("--muted");
    const border = cssVar("--border");
    const colors = labels.map((label, i) => {
      if (i === labels.length - 1) return accent;
      return label === district ? `${accent}99` : border;
    });

    if (chart) chart.destroy();
    chart = new window.Chart(canvas, {
      type: "bar",
      data: { labels, datasets: [{ data: values, backgroundColor: colors, borderRadius: 6 }] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => `${formatKzt(ctx.parsed.y)} ₸ за м²` } },
        },
        scales: {
          x: { ticks: { color: muted, maxRotation: 0, minRotation: 0 }, grid: { display: false } },
          y: {
            beginAtZero: true,
            ticks: { color: muted, callback: (v) => `${formatNumber.format(v / 1000)} тыс.` },
            grid: { color: border },
          },
        },
      },
    });
  }

  /* ------------------------------------------------------ Initialisation */

  function fillSelect(select, options) {
    select.replaceChildren(
      ...options.map((o) => {
        const opt = document.createElement("option");
        opt.value = o.value;
        opt.textContent = o.label;
        return opt;
      })
    );
  }

  function renderDataNotice(info) {
    const notice = info.is_synthetic ? info.notice : "";
    const banner = $("data-banner");
    banner.textContent = notice;
    banner.hidden = !notice;
    $("footer-notice").textContent = notice;
    $("footer-model").textContent = `Модель ${info.model_version} | данные: ${info.data_source_label}`;
  }

  async function init() {
    $("year_built-hint").textContent = `от ${LIMITS.year_built.min} до ${LIMITS.year_built.max}`;
    form.elements.year_built.min = LIMITS.year_built.min;
    form.elements.year_built.max = LIMITS.year_built.max;
    setFormValues(DEFAULTS);
    showState("empty");

    try {
      const [refs, info, stats] = await Promise.all([
        api("/districts"), api("/model-info"), api("/stats/districts"),
      ]);
      fillSelect(form.elements.district, refs.districts);
      fillSelect(form.elements.building_type, refs.building_types);
      fillSelect(form.elements.condition, refs.conditions);
      districtStats = stats.districts;
      renderDataNotice(info);
      setFormValues(DEFAULTS);
    } catch (err) {
      $("error-message").textContent = "Не удалось загрузить справочники. Обновите страницу.";
      showState("error");
    }
  }

  // Event wiring
  form.addEventListener("submit", submit);
  form.addEventListener("focusout", (e) => {
    // Inline validation when the user leaves a field.
    const name = e.target.name;
    if (name && [...SELECT_FIELDS, ...NUMBER_FIELDS].includes(name)) {
      showError(name, validateField(name, readForm()));
    }
  });
  $("fill-example").addEventListener("click", () => setFormValues(EXAMPLE));
  $("reset-form").addEventListener("click", () => { setFormValues(DEFAULTS); showState("empty"); });
  $("retry-button").addEventListener("click", () => submit());
  $("theme-toggle").addEventListener("click", toggleTheme);

  init();
})();
