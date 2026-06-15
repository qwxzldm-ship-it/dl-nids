/* DL-NIDS 仪表盘 JS — 实验统计分析 */
let modelChart = null, trendChart = null;

$(function () {
    loadStats();
    setInterval(loadStats, 10000);
});

function loadStats() {
    $.get("/api/experiments/stats", function (s) {
        $("#cardTotalExp").text(s.total_experiments || 0);
        $("#cardTotalFlows").text((s.total_flows || 0).toLocaleString());
        $("#cardAvgConf").text((s.avg_confidence * 100).toFixed(1) + "%");
        $("#cardModelCount").text((s.model_usage || []).length);

        // 模型使用饼图
        const modelUsage = s.model_usage || [];
        if (modelChart) modelChart.destroy();
        const ctx1 = document.getElementById("modelUsageChart").getContext("2d");
        modelChart = new Chart(ctx1, {
            type: "doughnut",
            data: {
                labels: modelUsage.map(m => m.model + " (" + m.count + ")"),
                datasets: [{
                    data: modelUsage.map(m => m.count),
                    backgroundColor: ["rgba(13,110,253,0.7)","rgba(25,135,84,0.7)","rgba(255,193,7,0.7)","rgba(220,53,69,0.7)","rgba(111,66,193,0.7)"],
                    borderWidth: 1,
                }],
            },
            options: {
                responsive: true,
                plugins: {
                    legend: { position: "bottom" },
                    tooltip: { callbacks: { label: ctx => ctx.label } },
                },
            },
        });

        // 每日趋势折线图
        const daily = s.daily_experiments || [];
        if (trendChart) trendChart.destroy();
        const ctx2 = document.getElementById("dailyTrendChart").getContext("2d");
        trendChart = new Chart(ctx2, {
            type: "line",
            data: {
                labels: daily.map(d => d.date),
                datasets: [{
                    label: "实验次数", data: daily.map(d => d.count),
                    borderColor: "rgb(13,110,253)", backgroundColor: "rgba(13,110,253,0.1)",
                    fill: true, tension: 0.3, pointRadius: 4, pointBackgroundColor: "rgb(13,110,253)",
                }],
            },
            options: {
                responsive: true,
                scales: {
                    x: { title: { display: true, text: "日期" } },
                    y: { beginAtZero: true, ticks: { stepSize: 1 }, title: { display: true, text: "实验次数" } },
                },
            },
        });

        // 最近实验表
        const tbody = $("#recentTableBody").empty();
        const recent = s.recent || [];
        if (recent.length === 0) {
            tbody.html('<tr><td colspan="7" class="text-center text-muted py-4">暂无实验记录，请先运行检测</td></tr>');
        } else {
            recent.forEach(function (e) {
                const time = (e.created_at || "").replace("T", " ").slice(0, 19);
                const confColor = (e.avg_confidence || 0) >= 0.9 ? "text-success fw-bold" : "text-warning";
                tbody.append(
                    "<tr>" +
                    "<td>" + e.id + "</td>" +
                    "<td>" + e.experiment_name + "</td>" +
                    "<td><small>" + e.model_name + "</small></td>" +
                    "<td>" + (e.total_flows || 0) + "</td>" +
                    "<td>" + ((e.attack_ratio || 0) * 100).toFixed(1) + "%</td>" +
                    '<td class="' + confColor + '">' + ((e.avg_confidence || 0) * 100).toFixed(1) + "%</td>" +
                    "<td><small>" + time + "</small></td>" +
                    "</tr>"
                );
            });
        }
    });
}
