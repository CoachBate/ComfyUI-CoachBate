// Every CoachBate node with a `filename_prefix` widget gets the same %tag%
// expansion as the stock save nodes, applied by the frontend when queueing:
//   %date:yyMMdd%        -> 261115
//   %Node.widget_name%   -> that widget's value; "Node" is the node's
//                           "Node name for S&R" property or its title,
//                           searched through subgraphs too
// The server also expands %date:...% (filename_tokens.py) for prompts posted
// straight to the API, which never pass through here.
import { app } from "../../../scripts/app.js";
import { applyTextReplacements } from "../../../scripts/utils.js";

const WIDGET = "filename_prefix";

function bind(node) {
    const widget = node.widgets?.find((w) => w.name === WIDGET);
    if (!widget || widget._cbTextReplacementsBound) {
        return;
    }
    widget._cbTextReplacementsBound = true;
    widget.serializeValue = () => applyTextReplacements(app, widget.value);
}

app.registerExtension({
    name: "CoachBate.FilenamePrefix",
    nodeCreated(node) {
        const type = node.comfyClass ?? node.type ?? "";
        if (!type.startsWith("CoachBate")) {
            return;
        }
        bind(node);
        // Some nodes add their widgets after creation (format widgets, V3 remounts).
        setTimeout(() => bind(node), 0);
    },
});
