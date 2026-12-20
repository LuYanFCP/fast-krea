import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const STATUS_NODES = new Set([
    "FastKreaLora",
    "FastKreaLoraStack",
    "FastKreaSampler",
    "FastQwen21Sampler",
    "FastMossSampler",
]);

function setNodeStatusText(node, textLines) {
    if (!textLines || textLines.length === 0) return;
    const text = Array.isArray(textLines) ? textLines.join("\n") : String(textLines);
    let w = node.widgets?.find((x) => x.name === "fk_status_preview");
    if (!w) {
        const res = ComfyWidgets["STRING"](
            node,
            "fk_status_preview",
            ["STRING", { multiline: true }],
            app
        );
        w = res.widget;
        w.serialize = false;
        if (w.inputEl) {
            w.inputEl.readOnly = true;
            w.inputEl.style.opacity = 0.85;
            w.inputEl.style.fontSize = "11px";
            w.inputEl.style.fontFamily = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
        }
    }
    w.value = text;
    requestAnimationFrame(() => {
        const sz = node.computeSize();
        node.setSize([Math.max(node.size[0], sz[0]), Math.max(node.size[1], sz[1])]);
        node.setDirtyCanvas(true, true);
    });
}

app.registerExtension({
    name: "fast-krea.inline-status",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!STATUS_NODES.has(nodeData.name)) return;
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            if (message?.text) {
                setNodeStatusText(this, message.text);
            }
        };
    },
});
