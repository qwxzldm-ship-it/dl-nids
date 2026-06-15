/* 用户端检测页面 JS */
const socket = io();
let binaryChart = null, multiChart = null;
let lastResult = null;  // 保存最近一次检测结果（供报告下载）

// 请求桌面通知权限
function requestNotifyPermission() {
    if (!("Notification" in window)) return;
    if (Notification.permission === "default") {
        Notification.requestPermission();
    }
}

$(function () {
    requestNotifyPermission();
    // 点击页面任意处请求权限（浏览器要求由用户手势触发）
    $(document).one("click", requestNotifyPermission);

    updateModelList();

    // 加载模型
    $("#loadModelBtn").click(function () {
        const name = $("#modelSelect").val();
        if (!name) return alert("请选择模型");
        const btn = $(this).prop("disabled", true);
        $.ajax({
            url: "/api/user/models/load", type: "POST",
            contentType: "application/json",
            data: JSON.stringify({ name: name }),
            success: function (r) {
                if (r.success) {
                    updateModelInfo(r.info);
                    $("#modelStatus").html('<span class="badge bg-success">已加载: ' + name +
                        ' (' + (r.info.mode === 'classification' ? '多分类' : '重构') + ')</span>');
                    $("#runBtn").prop("disabled", false);
                } else {
                    alert("加载失败: " + r.error);
                }
            },
            error: function (xhr) {
                alert("加载失败: " + ((xhr.responseJSON && xhr.responseJSON.error) || "服务器错误"));
            },
            complete: function () { btn.prop("disabled", false); }
        });
    });

    // 执行检测
    $("#runBtn").click(function () {
        const file = $("#csvFile")[0].files[0];
        if (!file) return alert("请选择 CSV 文件");
        const btn = $(this).prop("disabled", true);
        const fd = new FormData();
        fd.append("file", file);
        $("#loadingArea").show();
        $("#emptyArea, #summaryRow, #chartsRow, #tableCard").hide();

        $.ajax({
            url: "/api/user/detect", type: "POST", data: fd,
            processData: false, contentType: false,
            success: function (r) {
                if (r.success) displayResults(r);
                else alert("检测失败: " + r.error);
            },
            error: function (xhr) {
                alert("错误: " + ((xhr.responseJSON && xhr.responseJSON.error) || "服务器错误"));
            },
            complete: function () {
                $("#loadingArea").hide();
                btn.prop("disabled", false);
            }
        });
    });

    // 告警通知
    socket.on("alert_notification", function (data) {
        // 桌面通知
        if ("Notification" in window && Notification.permission === "granted") {
            new Notification(data.title, {
                body: data.body,
                icon: "https://cdn.jsdelivr.net/npm/font-awesome@4.7.0/css/font-awesome.min.css",
                tag: "dl-nids-alert",
            });
        }
        // 页面内告警横幅
        var tops = (data.top_attacks || []).map(function (a) { return a.type + "(" + a.count + ")"; }).join(", ");
        $("#alertBanner").show();
        $("#alertTitle").text(data.title + " — " + data.attack_ratio + "%");
        $("#alertBody").html(
            "攻击类型: " + tops + " | 置信度: " + data.confidence + "% | " + data.timestamp
        );
        $("#reportBtn").show();
    });

    // 下载报告
    $("#reportBtn").click(function () {
        if (!lastResult) return;
        var filename = prompt("报告文件名:", "DL-NIDS_检测报告_" + new Date().toISOString().slice(0, 10));
        if (!filename) return;
        $.ajax({
            url: "/api/user/detect/report",
            type: "POST",
            contentType: "application/json",
            data: JSON.stringify({
                experiment_name: filename,
                filename: lastResult.filename || "unknown.csv",
                result: lastResult,
            }),
            xhrFields: { responseType: "blob" },
            success: function (blob, status, xhr) {
                var url = URL.createObjectURL(blob);
                var a = document.createElement("a");
                a.href = url;
                a.download = (filename || "report") + ".pdf";
                document.body.appendChild(a);
                a.click();
                URL.revokeObjectURL(url);
                document.body.removeChild(a);
            },
            error: function () { alert("报告生成失败"); },
        });
    });

    // 实时监听管理员操作
    socket.on("models_updated", function (data) {
        updateModelList();
        if (data.action === "toggle" && !data.enabled) {
            // 如果管理员禁用了当前已加载的模型
            if ($("#modelSelect option:selected").val() === data.name) {
                alert("⚠ 管理员已禁用模型 '" + data.name + "'，请选择其他模型。");
                $("#modelStatus").html('<span class="badge bg-danger">模型已被管理员禁用</span>');
                $("#runBtn").prop("disabled", true);
            }
        }
    });

    // 退出
    $("#logoutBtn").click(function () {
        $.ajax({
            url: "/api/auth/logout", type: "POST",
            contentType: "application/json", data: "{}",
            success: function () { window.location.href = "/login"; }
        });
    });
});

function updateModelList() {
    $.get("/api/user/models", function (r) {
        const sel = $("#modelSelect");
        const cur = sel.val();
        sel.find("option:not(:first)").remove();
        let found = false;
        (r.available || []).forEach(function (m) {
            sel.append('<option value="' + m + '">' + m + '</option>');
            if (m === cur) found = true;
        });
        if (!found && cur && r.available.length > 0) {
            // 当前模型被禁用，自动选第一个
            sel.val(r.available[0]);
        }
    });
}

function updateModelInfo(info) {
    $("#modelInfoCard").show();
    $("#modelInfoBody").html(
        '<p class="mb-1"><strong>名称:</strong> ' + info.name + '</p>' +
        '<p class="mb-1"><strong>模式:</strong> <span class="badge ' +
        (info.mode === 'classification' ? 'bg-primary' : 'bg-warning text-dark') + '">' +
        (info.mode === 'classification' ? '多分类 (5类)' : '重构误差检测') + '</span></p>' +
        '<p class="mb-1"><strong>参数量:</strong> ' + (info.params || '?').toLocaleString() + '</p>'
    );
}

function displayResults(r) {
    lastResult = r;  // 保存供报告下载
    $("#emptyArea").hide();
    $("#summaryRow, #chartsRow, #tableCard").show();

    $("#statTotal").text(r.total_flows.toLocaleString());

    if (r.mode === "classification") {
        var cc = r.class_counts || {};
        var normalCount = cc["Normal"] || 0;
        var attackCount = r.total_flows - normalCount;
        $("#statAttack").text(attackCount.toLocaleString());
        $("#statConf").text(((r.avg_confidence || 0) * 100).toFixed(1) + "%");
        $("#flowCount").text("显示前 " + r.flows.length + " / " + r.total_flows + " 条");

        // 二分类环形图
        if (binaryChart) binaryChart.destroy();
        var bCtx = document.getElementById("binaryChart");
        if (bCtx) {
            binaryChart = new Chart(bCtx.getContext("2d"), {
                type: "doughnut",
                data: {
                    labels: ["正常 (" + normalCount.toLocaleString() + ")",
                             "攻击 (" + attackCount.toLocaleString() + ")"],
                    datasets: [{
                        data: [normalCount, attackCount],
                        backgroundColor: ["rgba(40,167,69,0.75)", "rgba(220,53,69,0.75)"],
                        borderColor: ["#28a745", "#dc3545"],
                        borderWidth: 2,
                    }],
                },
                options: {
                    responsive: true, cutout: "60%",
                    plugins: {
                        legend: { position: "bottom" },
                        title: { display: true, text: "二分类：正常 vs 攻击", font: { size: 14 } },
                    },
                },
            });
        }

        // 五分类环形图
        if (multiChart) multiChart.destroy();
        var mCtx = document.getElementById("multiChart");
        var classLabels = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"];
        var classColors = ["rgba(40,167,69,0.75)","rgba(220,53,69,0.75)","rgba(255,80,0,0.75)","rgba(255,193,7,0.75)","rgba(111,66,193,0.75)"];
        var classData = classLabels.map(function (c) { return cc[c] || 0; });
        if (mCtx) {
            multiChart = new Chart(mCtx.getContext("2d"), {
                type: "doughnut",
                data: {
                    labels: classLabels.map(function (c, i) { return c + " (" + classData[i] + ")"; }),
                    datasets: [{
                        data: classData,
                        backgroundColor: classColors,
                        borderWidth: 2,
                    }],
                },
                options: {
                    responsive: true, cutout: "55%",
                    plugins: {
                        legend: { position: "bottom" },
                        title: { display: true, text: "五分类分布", font: { size: 14 } },
                        tooltip: {
                            callbacks: {
                                label: function (ctx) {
                                    return ctx.label + " (" + (ctx.raw / r.total_flows * 100).toFixed(1) + "%)";
                                },
                            },
                        },
                    },
                },
            });
        }

        // 结果表格 — 自适应显示可用字段
        var tbody = $("#flowTableBody").empty();
        var headerRow = $("#flowTableHeadRow");
        // 检测第一条 flow 有哪些字段
        var sample = r.flows[0] || {};
        var hasIP = sample.hasOwnProperty("Source IP");
        if (!headerRow.data("inited")) {
            var ths = "<tr id='flowTableHeadRow' data-inited='1'><th>#</th>" +
                (hasIP ? "<th>源 IP</th><th>目的 IP</th>" : "") +
                "<th>预测类别</th><th>置信度</th><th>Top-3</th></tr>";
            $("#detectionTable thead").html(ths);
        }

        r.flows.forEach(function (f) {
            var cls = f.predicted_class || "?";
            var isNormal = cls === "Normal";
            var badge = isNormal ? "bg-success" :
                (cls === "DoS" || cls === "DDoS" ? "bg-danger" :
                    (cls === "Bot" ? "bg-warning text-dark" : "bg-purple"));
            var conf = ((f.confidence || 0) * 100).toFixed(1);
            var confColor = conf >= 90 ? "text-success fw-bold" : conf >= 70 ? "text-warning" : "text-danger";
            var top3 = (f.top3 || []).map(function (t) { return t.class + " " + (t.prob * 100).toFixed(0) + "%"; }).join(", ");
            var cols = "<td>" + f.index + "</td>";
            if (hasIP) cols += "<td>" + (f["Source IP"] || "-") + "</td><td>" + (f["Destination IP"] || "-") + "</td>";
            cols += '<td><span class="badge ' + badge + '">' + cls + "</span></td>" +
                '<td class="' + confColor + '">' + conf + "%</td>" +
                "<td><small>" + (top3 || "-") + "</small></td>";
            tbody.append("<tr>" + cols + "</tr>");
        });
    }
}
