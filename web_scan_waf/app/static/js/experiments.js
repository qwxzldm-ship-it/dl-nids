/* DL-NIDS 实验日志 JS */
let page = 0, limit = 20, total = 0, currentDetailId = null;

$(function () {
    loadModelFilter();
    loadExperiments();

    $("#searchBtn").click(function () { page = 0; loadExperiments(); });
    $("#refreshBtn").click(function () { page = 0; loadExperiments(); });
    $("#searchInput").on("keydown", function (e) { if (e.key === "Enter") { page = 0; loadExperiments(); } });

    $("#prevBtn").click(function () { if (page > 0) { page--; loadExperiments(); } });
    $("#nextBtn").click(function () { page++; loadExperiments(); });

    $("#deleteBtn").click(function () {
        if (!currentDetailId) return;
        if (!confirm("确定删除实验 #" + currentDetailId + "？此操作不可撤销。")) return;
        $.ajax({ url: "/api/experiments/" + currentDetailId, type: "DELETE",
            success: function (r) {
                if (r.success) { $("#detailModal").modal("hide"); loadExperiments(); }
                else alert("删除失败: " + r.error);
            }, error: function () { alert("服务器错误"); }
        });
    });
});

function loadModelFilter() {
    $.get("/api/admin/models", function (r) {
        const sel = $("#modelFilter");
        (r.models || []).forEach(function (m) {
            sel.append('<option value="' + m.name + '">' + m.name + "</option>");
        });
    });
}

function loadExperiments() {
    const params = $.param({
        limit: limit, offset: page * limit,
        search: $("#searchInput").val(),
        model: $("#modelFilter").val(),
        operator: $("#operatorFilter").val(),
    });
    $.get("/api/experiments?" + params, function (r) {
        total = r.total || 0;
        renderTable(r.experiments || []);
        updatePagination();
    });
}

function renderTable(experiments) {
    const tbody = $("#expTableBody").empty();
    if (experiments.length === 0) {
        tbody.html('<tr><td colspan="10" class="text-center text-muted py-4">暂无实验记录</td></tr>');
        return;
    }
    experiments.forEach(function (e) {
        const modeBadge = e.mode === "classification"
            ? '<span class="badge bg-primary">分类</span>'
            : '<span class="badge bg-warning text-dark">重构</span>';
        const confDisplay = e.mode === "classification"
            ? ((e.avg_confidence || 0) * 100).toFixed(1) + "%"
            : ((e.attack_ratio || 0) * 100).toFixed(1) + "%";
        const confColor = (e.avg_confidence || 0) >= 0.9 ? "text-success" : "text-warning";
        const time = (e.created_at || "").replace("T", " ").slice(0, 19);

        tbody.append(
            "<tr>" +
            "<td>" + e.id + "</td>" +
            "<td><a href='#' class='exp-detail' data-id='" + e.id + "'>" + e.experiment_name + "</a></td>" +
            "<td>" + (e.operator_name || "-") + "</td>" +
            "<td><small>" + e.model_name + "</small></td>" +
            "<td>" + modeBadge + "</td>" +
            "<td><small>" + (e.filename || "-") + "</small></td>" +
            "<td>" + (e.total_flows || 0) + "</td>" +
            '<td class="' + confColor + ' fw-bold">' + confDisplay + "</td>" +
            "<td><small>" + time + "</small></td>" +
            '<td><button class="btn btn-outline-secondary btn-sm view-btn" data-id="' + e.id +
            '"><i class="fa fa-eye"></i></button></td>' +
            "</tr>"
        );
    });

    // 绑定事件
    $(".exp-detail, .view-btn").click(function (e) {
        e.preventDefault();
        showDetail($(this).data("id"));
    });
}

function showDetail(eid) {
    currentDetailId = eid;
    $.get("/api/experiments/" + eid, function (r) {
        if (!r.success) return alert("实验不存在");
        const e = r.experiment;
        $("#detailTitle").text("实验 #" + e.id + " — " + e.experiment_name);

        let ccHtml = "";
        const cc = e.class_counts || {};
        if (Object.keys(cc).length > 0) {
            ccHtml = "<table class='table table-sm'><tr>";
            for (const [cls, count] of Object.entries(cc)) {
                ccHtml += "<th>" + cls + "</th>";
            }
            ccHtml += "</tr><tr>";
            for (const count of Object.values(cc)) {
                ccHtml += "<td>" + count + "</td>";
            }
            ccHtml += "</tr></table>";
        }

        $("#detailBody").html(
            "<div class='row'>" +
            "<div class='col-md-6'>" +
            "<p><strong>实验名称:</strong> " + e.experiment_name + "</p>" +
            "<p><strong>操作者:</strong> " + (e.operator_name || "-") + "</p>" +
            "<p><strong>模型:</strong> " + e.model_name + " (" + (e.model_type || "?") + ")</p>" +
            "<p><strong>模式:</strong> " + e.mode + "</p>" +
            "<p><strong>参数量:</strong> " + (e.model_params || 0).toLocaleString() + "</p>" +
            "</div>" +
            "<div class='col-md-6'>" +
            "<p><strong>文件:</strong> " + (e.filename || "-") + "</p>" +
            "<p><strong>总流数:</strong> " + (e.total_flows || 0) + "</p>" +
            "<p><strong>平均置信度:</strong> " + ((e.avg_confidence || 0) * 100).toFixed(1) + "%</p>" +
            "<p><strong>攻击流占比:</strong> " + ((e.attack_ratio || 0) * 100).toFixed(1) + "%</p>" +
            "<p><strong>耗时:</strong> " + (e.elapsed_seconds || 0).toFixed(2) + "s</p>" +
            "<p><strong>时间:</strong> " + (e.created_at || "-") + "</p>" +
            "</div></div>" +
            "<hr><h6>类别分布</h6>" + ccHtml +
            "<hr><h6>备注</h6><p class='text-muted'>" + (e.notes || "无") + "</p>"
        );
        $("#detailModal").modal("show");
    });
}

function updatePagination() {
    const maxPage = Math.max(0, Math.ceil(total / limit) - 1);
    $("#pageInfo").text("第 " + (page + 1) + " / " + (maxPage + 1) + " 页 (共 " + total + " 条)");
    $("#prevBtn").prop("disabled", page <= 0);
    $("#nextBtn").prop("disabled", page >= maxPage);
    $("#paginationRow").toggle(total > limit);
    $("#expCount").text("共 " + total + " 条实验记录");
}
