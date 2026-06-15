/* 管理员仪表盘 JS */
let modelChart = null, trendChart = null;

$(function () {
    loadStats();
    setInterval(loadStats, 15000);
    $("#logoutBtn").click(function () {
        $.post("/api/auth/logout", function () { window.location.href = "/login"; });
    });
});

function loadStats() {
    $.get("/api/admin/stats", function (s) {
        $("#cExps").text(s.total_experiments || 0);
        $("#cFlows").text((s.total_flows || 0).toLocaleString());
        $("#cModels").text(s.enabled_models + " / " + s.total_models);
        $("#cUsers").text(s.total_users || 0);

        // 模型使用饼图
        const mu = s.model_usage || [];
        if (modelChart) modelChart.destroy();
        const ctx1 = document.getElementById("modelChart").getContext("2d");
        modelChart = new Chart(ctx1, {
            type: "doughnut",
            data: {
                labels: mu.map(m => m.model + " (" + m.count + ")"),
                datasets: [{
                    data: mu.map(m => m.count),
                    backgroundColor: ["#0d6efd","#198754","#ffc107","#dc3545","#6f42c1"],
                }],
            },
            options: { responsive: true, plugins: { legend: { position: "bottom" } } },
        });

        // 每日趋势
        const daily = s.daily_experiments || [];
        if (trendChart) trendChart.destroy();
        const ctx2 = document.getElementById("trendChart").getContext("2d");
        trendChart = new Chart(ctx2, {
            type: "line",
            data: {
                labels: daily.map(d => d.date),
                datasets: [{
                    label: "实验次数", data: daily.map(d => d.count),
                    borderColor: "#0d6efd", backgroundColor: "rgba(13,110,253,0.1)",
                    fill: true, tension: 0.3, pointRadius: 4,
                }],
            },
            options: { responsive: true, scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } } },
        });

        // 最近实验
        const tbody = $("#recentBody").empty();
        (s.recent || []).forEach(e => {
            tbody.append("<tr><td>" + e.id + "</td><td>" + e.experiment_name + "</td><td>" +
                (e.operator_name||"-") + "</td><td><small>" + e.model_name + "</small></td><td>" +
                (e.total_flows||0) + "</td><td>" + ((e.attack_ratio||0)*100).toFixed(1) + "%</td><td>" +
                ((e.avg_confidence||0)*100).toFixed(1) + "%</td><td><small>" +
                (e.created_at||"").slice(0,19) + "</small></td></tr>");
        });
    });
}
