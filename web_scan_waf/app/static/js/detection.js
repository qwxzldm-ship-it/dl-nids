/* DL-NIDS 检测页面 JS — 支持分类模式 + 重构模式 */
const socket = io();
let chart1 = null, chart2 = null;
let currentMode = null;
const CLASS_COLORS = {
    "Normal": "rgba(40,167,69,0.7)",
    "DoS": "rgba(220,53,69,0.7)",
    "DDoS": "rgba(255,80,0,0.7)",
    "Bot": "rgba(255,193,7,0.7)",
    "Web Attack": "rgba(111,66,193,0.7)",
};
const CLASS_BORDER = {
    "Normal": "#28a745",
    "DoS": "#dc3545",
    "DDoS": "#e05010",
    "Bot": "#ffc107",
    "Web Attack": "#6f42c1",
};

$(function () {
    updateModelUI();

    // 加载模型
    $("#loadModelBtn").click(function () {
        const name = $("#modelSelect").val();
        if (!name) return alert("请先选择一个模型");
        $(this).prop("disabled", true).html('<span class="spinner-border spinner-border-sm"></span> 加载中...');
        $.post("/api/models/load", JSON.stringify({ name: name }), function (r) {
            if (r.success) {
                updateModelInfo(r.info);
                currentMode = r.info.mode || "reconstruction";
                updateModeUI(currentMode);
                $("#modelStatus").html('<span class="badge bg-success">已加载: ' + name +
                    ' <small>(' + currentMode + ')</small></span>');
                $("#runDetectionBtn").prop("disabled", false);
            } else {
                $("#modelStatus").html('<span class="badge bg-danger">' + r.error + "</span>");
            }
        }, "json").always(function () {
            $("#loadModelBtn").prop("disabled", false).html('<i class="fa fa-plug"></i> 加载模型');
        });
    });

    // 快速构建未训练模型
    $(".quick-model").click(function () {
        const type = $(this).data("type");
        $(this).prop("disabled", true);
        $.post("/api/models/build_untrained", JSON.stringify({ type: type }), function (r) {
            if (r.success) {
                updateModelInfo(r.info);
                currentMode = "reconstruction";
                updateModeUI("reconstruction");
                $("#modelStatus").html('<span class="badge bg-warning">演示模型: ' + type + ' (重构)</span>');
                $("#runDetectionBtn").prop("disabled", false);
            }
        }, "json").always(function () {
            $(".quick-model").prop("disabled", false);
        });
    });

    // 百分位滑块
    $("#percentileSlider").on("input", function () {
        $("#percentileLabel").text(parseFloat(this.value).toFixed(1) + "%");
    });

    // 运行检测
    $("#runDetectionBtn").click(function () {
        const file = $("#csvFile")[0].files[0];
        if (!file) return alert("请先选择 CSV 文件");

        const formData = new FormData();
        formData.append("file", file);
        formData.append("percentile", $("#percentileSlider").val());
        formData.append("experiment_name", $("#expName").val() || ("检测_" + new Date().toISOString().slice(5,16).replace("T","_")));
        formData.append("operator_name", $("#expOperator").val());
        formData.append("notes", $("#expNotes").val());
        formData.append("save_to_db", $("#saveToDB").is(":checked") ? "true" : "false");

        $(this).prop("disabled", true);
        $("#emptyState, #resultSummary, #resultCharts, #flowTableCard").hide();
        $("#detectionLoading").show();
        $("#loadingText").text(currentMode === "classification" ? "模型分类推理中..." : "重构误差计算中...");

        $.ajax({
            url: "/api/detect",
            type: "POST",
            data: formData,
            processData: false,
            contentType: false,
            success: function (r) {
                if (r.success) displayResults(r);
                else alert("检测失败: " + r.error);
            },
            error: function () { alert("服务器错误"); },
            complete: function () {
                $("#detectionLoading").hide();
                $("#runDetectionBtn").prop("disabled", false);
            }
        });
    });

    // Socket 事件
    socket.on("model_loaded", function (info) {
        updateModelInfo(info);
        currentMode = info.mode || "reconstruction";
        updateModeUI(currentMode);
    });
});

function updateModeUI(mode) {
    if (mode === "classification") {
        $("#percentileGroup").hide();
        $("#modeHint").text("（分类模式 — 无需阈值）");
        $("#statAttackLabel").text("攻击数");
        $("#statConfLabel").text("平均置信度");
    } else {
        $("#percentileGroup").show();
        $("#modeHint").text("（重构模式）");
        $("#statAttackLabel").text("异常数");
        $("#statConfLabel").text("异常比例");
    }
}

function updateModelUI() {
    $.get("/api/models", function (r) {
        const sel = $("#modelSelect");
        sel.find("option:not(:first)").remove();
        (r.available || []).forEach(function (m) {
            sel.append('<option value="' + m + '">' + m + "</option>");
        });
        if (r.model_loaded) {
            currentMode = r.mode || "reconstruction";
            updateModeUI(currentMode);
            $("#modelStatus").html('<span class="badge bg-success">已加载: ' + r.loaded +
                ' <small>(' + currentMode + ')</small></span>');
            $("#runDetectionBtn").prop("disabled", false);
        }
    });
}

function updateModelInfo(info) {
    $("#modelInfoCard").show();
    $("#modelInfoBody").html(
        "<p><strong>名称:</strong> " + info.name + "</p>" +
        "<p><strong>模式:</strong> <span class='badge " +
        (info.mode === "classification" ? "bg-primary" : "bg-warning") + "'>" +
        (info.mode || "reconstruction") + "</span></p>" +
        "<p><strong>参数量:</strong> " + (info.params || "?").toLocaleString() + "</p>" +
        "<p><strong>输入维度:</strong> " + (info.input_dim || 77) + "</p>"
    );
}

function displayResults(r) {
    $("#resultSummary, #resultCharts, #flowTableCard").show();

    // 统计卡片
    $("#statTotal").text(r.total_flows);
    $("#statElapsed").text(r.elapsed + "s");

    if (r.mode === "classification") {
        displayClassificationResults(r);
    } else {
        displayReconstructionResults(r);
    }
}

function displayClassificationResults(r) {
    const cc = r.class_counts || {};
    const labels = r.class_labels || Object.keys(cc);
    const counts = labels.map(l => cc[l] || 0);
    const colors = labels.map(l => CLASS_COLORS[l] || "rgba(100,100,100,0.7)");
    const borders = labels.map(l => CLASS_BORDER[l] || "#666");

    $("#statAttack").text(r.attack_count || 0);
    $("#statConf").text(((r.avg_confidence || 0) * 100).toFixed(1) + "%");
    $("#flowCount").text("显示 " + r.flows.length + " / " + r.total_flows + " 条");

    // 类别分布柱状图
    if (chart1) chart1.destroy();
    const ctx1 = document.getElementById("chart1").getContext("2d");
    chart1 = new Chart(ctx1, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [{
                label: "流数量",
                data: counts,
                backgroundColor: colors,
                borderColor: borders,
                borderWidth: 1,
            }],
        },
        options: {
            responsive: true,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: ctx => ctx.raw + " 条 (" + (ctx.raw / r.total_flows * 100).toFixed(1) + "%)",
                    },
                },
            },
            scales: {
                x: { title: { display: true, text: "类别" } },
                y: { beginAtZero: true, title: { display: true, text: "流数量" } },
            },
        },
    });
    $("#chart1Title").text("五分类分布");

    // 正常vs攻击饼图
    if (chart2) chart2.destroy();
    const normalCount = cc["Normal"] || 0;
    const attackCount = r.total_flows - normalCount;
    const ctx2 = document.getElementById("chart2").getContext("2d");
    chart2 = new Chart(ctx2, {
        type: "doughnut",
        data: {
            labels: ["正常 (" + normalCount + ")", "攻击 (" + attackCount + ")"],
            datasets: [{
                data: [normalCount, attackCount],
                backgroundColor: ["rgba(40,167,69,0.7)", "rgba(220,53,69,0.7)"],
                borderWidth: 1,
            }],
        },
        options: {
            responsive: true,
            plugins: {
                legend: { position: "bottom" },
                title: { display: true, text: "平均置信度: " + ((r.avg_confidence || 0) * 100).toFixed(1) + "%" },
            },
        },
    });
    $("#chart2Title").text("正常 vs 攻击");

    // 分类流列表
    $("#flowTableHead").html(
        "<tr><th>#</th><th>源 IP</th><th>目的 IP</th><th>预测类别</th><th>置信度</th><th>Top-3</th></tr>"
    );
    const tbody = $("#flowTableBody").empty();
    r.flows.forEach(function (f) {
        const cls = f.predicted_class || "?";
        const isNormal = cls === "Normal";
        const badgeColor = isNormal ? "bg-success" :
            (cls === "DoS" || cls === "DDoS" ? "bg-danger" :
                (cls === "Bot" ? "bg-warning text-dark" : "bg-purple"));
        const conf = ((f.confidence || 0) * 100).toFixed(1);
        const confColor = conf >= 90 ? "text-success fw-bold" : conf >= 70 ? "text-warning" : "text-danger";
        const top3 = (f.top3 || []).map(t => t.class + " " + (t.prob * 100).toFixed(0) + "%").join(", ");
        tbody.append(
            "<tr>" +
            "<td>" + f.index + "</td>" +
            "<td>" + (f["Source IP"] || "-") + "</td>" +
            "<td>" + (f["Destination IP"] || "-") + "</td>" +
            '<td><span class="badge ' + badgeColor + '">' + cls + "</span></td>" +
            '<td class="' + confColor + '">' + conf + "%</td>" +
            "<td><small>" + top3 + "</small></td>" +
            "</tr>"
        );
    });
}

function displayReconstructionResults(r) {
    const anomalyCount = r.anomaly_count || 0;
    $("#statAttack").text(anomalyCount);
    $("#statConf").text(((r.anomaly_ratio || 0) * 100).toFixed(1) + "%");
    $("#flowCount").text("显示 " + r.flows.length + " / " + r.total_flows + " 条");

    // 重构误差直方图
    const scores = r.scores || [];
    const preds = r.predictions || [];
    const normalScores = scores.filter((_, i) => preds[i] === 0);
    const attackScores = scores.filter((_, i) => preds[i] === 1);
    const bins = 50;
    const allMin = Math.min(...scores), allMax = Math.max(...scores);
    const binSize = (allMax - allMin) / bins || 0.01;

    function histogram(data) {
        const h = new Array(bins).fill(0);
        data.forEach(v => { const idx = Math.min(bins - 1, Math.floor((v - allMin) / binSize)); h[idx]++; });
        return h;
    }
    const labels = Array.from({ length: bins }, (_, i) => (allMin + i * binSize).toFixed(4));

    if (chart1) chart1.destroy();
    const ctx1 = document.getElementById("chart1").getContext("2d");
    chart1 = new Chart(ctx1, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [
                { label: "正常", data: histogram(normalScores), backgroundColor: "rgba(40,167,69,0.5)", borderColor: "#28a745", borderWidth: 0.5 },
                { label: "异常", data: histogram(attackScores), backgroundColor: "rgba(220,53,69,0.5)", borderColor: "#dc3545", borderWidth: 0.5 },
            ],
        },
        options: {
            responsive: true,
            plugins: { title: { display: true, text: "阈值: " + (r.threshold || 0).toFixed(6) } },
            scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { beginAtZero: true } },
        },
    });
    $("#chart1Title").text("重构误差分布");

    // 饼图
    if (chart2) chart2.destroy();
    const ctx2 = document.getElementById("chart2").getContext("2d");
    chart2 = new Chart(ctx2, {
        type: "doughnut",
        data: {
            labels: ["正常 (" + (r.total_flows - anomalyCount) + ")", "异常 (" + anomalyCount + ")"],
            datasets: [{ data: [r.total_flows - anomalyCount, anomalyCount],
                backgroundColor: ["rgba(40,167,69,0.7)", "rgba(220,53,69,0.7)"], borderWidth: 1 }],
        },
        options: { responsive: true, plugins: { legend: { position: "bottom" } } },
    });
    $("#chart2Title").text("检测结果饼图");

    // 重构误差流列表
    $("#flowTableHead").html(
        "<tr><th>#</th><th>源 IP</th><th>目的 IP</th><th>协议</th><th>重构误差</th><th>判定</th></tr>"
    );
    const tbody = $("#flowTableBody").empty();
    r.flows.forEach(function (f) {
        const isAttack = f.prediction === 1;
        const scoreColor = isAttack ? "text-danger fw-bold" : "text-success";
        const badge = isAttack ? '<span class="badge bg-danger">异常</span>' : '<span class="badge bg-success">正常</span>';
        tbody.append(
            "<tr>" +
            "<td>" + f.index + "</td>" +
            "<td>" + (f["Source IP"] || "-") + "</td>" +
            "<td>" + (f["Destination IP"] || "-") + "</td>" +
            "<td>" + (f["Protocol"] || "-") + "</td>" +
            '<td class="' + scoreColor + '">' + (f.score || 0).toFixed(6) + "</td>" +
            "<td>" + badge + "</td>" +
            "</tr>"
        );
    });
}
