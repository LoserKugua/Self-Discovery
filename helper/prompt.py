NEZHA_WINDOW_BLOCK = """Window:
- start: {window_start}
- end: {window_end}
- observed_pods: {observed_pods}
- span_count: {span_count}
- metric_count: {metric_count}
- log_count: {log_count}"""

NEZHA_LABEL_BLOCK = """has_anomaly={has_anomaly}
affected_pod={affected_pod}
anomaly_type={anomaly_type}
failure_type={failure_type}
anomaly_start={anomaly_start}
anomaly_end={anomaly_end}"""

AIOPS2021_WINDOW_BLOCK = """Window:
- start: {window_start}
- end: {window_end}
- observed_services: {observed_services}
- span_count: {span_count}
- metric_count: {metric_count}
- log_count: {log_count}"""

AIOPS2021_LABEL_BLOCK = """has_anomaly={has_anomaly}
affected_service={affected_service}
anomaly_type={anomaly_type}
failure_type={failure_type}
anomaly_start={anomaly_start}
anomaly_end={anomaly_end}"""

AIOPS2022_WINDOW_BLOCK = AIOPS2021_WINDOW_BLOCK

AIOPS2022_LABEL_BLOCK = """has_anomaly={has_anomaly}
affected_entity_level={affected_entity_level}
affected_entity={affected_entity}
anomaly_type={anomaly_type}
failure_type={failure_type}
anomaly_start={anomaly_start}
anomaly_end={anomaly_end}"""

AIOPS202203_WINDOW_BLOCK = AIOPS2022_WINDOW_BLOCK
AIOPS202203_LABEL_BLOCK = AIOPS2022_LABEL_BLOCK
AIOPS2025_WINDOW_BLOCK = AIOPS2022_WINDOW_BLOCK
AIOPS2025_LABEL_BLOCK = AIOPS2022_LABEL_BLOCK


NEZHA_ANOMALY_TYPE_SPECS = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly is a pronounced same-entity rise in CPU utilization or load at or just after the window start, reaching a high level or departing sharply from a stable baseline."
        ),
        "strong_examples": (
            "A large entity-local CPU rise may support CPU even when a broader aggregate remains low, especially with aligned impact.",
        ),
        "weak_examples": (
            "A modest or low-absolute CPU rise supported only by latency or service degradation is insufficient.",
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly is a pronounced path- or interface-level latency deviation, connection failure, packet abnormality, or name-resolution failure."
        ),
        "strong_examples": (
            "A pronounced same-path latency rise, including a one-direction rise from a near-zero baseline, when aligned with service impact.",
            "Aligned connection or name-resolution errors, packet loss, retransmission, corruption, or packet errors on the same path or network entity.",
        ),
        "weak_examples": (
            "Application, service, or request latency alone is insufficient without path- or interface-level network evidence.",
            "Tiny latency changes, raw traffic changes, or connection-count changes are insufficient when explained by ordinary workload or another anomaly type.",
        ),
    },
    {
        "name": "CODE_ERROR",
        "definition": (
            "A code error is an application exception, code-path failure, or abnormal return or status behavior on the affected entity. A stack trace is not required."
        ),
        "strong_examples": (
            "An explicit application exception or code-path failure on the affected entity near the window start, aligned with its impact.",
            "A clear same-entity abnormal return or status pattern. A success-rate collapse is only supporting evidence.",
        ),
        "weak_examples": (
            "Error, timeout, or success-rate metrics alone are insufficient without an explicit application fault or abnormal return.",
            "A generic downstream or propagated failure that does not identify an application fault on the affected entity is insufficient.",
        ),
    },
)


AIOPS2021_ANOMALY_TYPE_SPECS = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly is a pronounced same-entity rise in CPU utilization or load at or just after the window start, reaching a high level or departing sharply from a stable baseline."
        ),
        "strong_examples": (
            "A large entity-local CPU rise may support CPU even when a broader aggregate remains low, especially with aligned impact.",
        ),
        "weak_examples": (
            "A modest or low-absolute CPU rise supported only by latency or service degradation is insufficient.",
        ),
    },
    {
        "name": "DISK",
        "definition": (
            "A disk anomaly is I/O or capacity pressure shown by disk utilization, I/O wait, latency, queueing, read/write load, inode pressure, or space exhaustion."
        ),
        "strong_examples": (
            "A pronounced same-entity read or write rise may support DISK when temporally aligned and not explained by ordinary workload, even if broader disk metrics remain low.",
            "A pronounced I/O-wait spike or aligned disk utilization, latency, queueing, or capacity evidence supports DISK.",
        ),
        "weak_examples": (
            "Service impact or a small isolated disk fluctuation without direct storage pressure is insufficient.",
        ),
    },
    {
        "name": "JVM",
        "definition": (
            "A JVM anomaly is abnormal Java runtime behavior on the affected process or service, including high JVM CPU load, abnormal garbage collection, heap or memory-pool exhaustion, out-of-memory errors, runtime exceptions, or JVM-specific latency."
        ),
        "strong_examples": (
            "A pronounced Java-process or JVM CPU rise, frequent or full garbage collection with poor recovery, heap or memory-pool exhaustion, or an explicit out-of-memory error.",
            "An explicit JVM exception or JVM-specific latency not better explained by host resources, network behavior, or an application fault.",
        ),
        "weak_examples": (
            "Host resource pressure, service latency, or thread-count changes alone are insufficient without aligned JVM evidence.",
            "A rising JVM memory metric alone is insufficient without high utilization relative to its limit, sustained garbage-collection pressure, memory-pool exhaustion, or out-of-memory behavior.",
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "A memory anomaly is same-entity memory pressure or exhaustion at system, container, or process scope, shown by shrinking headroom or clear worsening."
        ),
        "strong_examples": (
            "A same-entity usage or working-set rise, free or available memory drop, allocation failure, swap or paging pressure, process growth, or memory-related kill.",
        ),
        "weak_examples": (
            "High but stable memory use is insufficient with healthy headroom and no other pressure evidence.",
            "An isolated or transient rise, or a large relative rise from a low baseline, is insufficient without reduced headroom or other pressure evidence.",
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly is a pronounced path- or interface-level latency deviation, connection failure, packet abnormality, or name-resolution failure."
        ),
        "strong_examples": (
            "A pronounced same-path latency rise, including a one-direction rise from a near-zero baseline, when aligned with service impact.",
            "Aligned connection or name-resolution errors, packet loss, retransmission, corruption, or packet errors on the same path or network entity.",
        ),
        "weak_examples": (
            "Application, service, or request latency alone is insufficient without path- or interface-level network evidence.",
            "Tiny latency changes, raw traffic changes, or connection-count changes are insufficient when explained by ordinary workload or another anomaly type.",
        ),
    },
)


AIOPS2022_ANOMALY_TYPE_SPECS = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly is a pronounced same-entity rise in CPU utilization or load at or just after the window start, reaching a high level or departing sharply from a stable baseline."
        ),
        "strong_examples": (
            "A large entity-local CPU rise may support CPU even when a broader aggregate remains low, especially with aligned impact.",
        ),
        "weak_examples": (
            "A modest or low-absolute CPU rise supported only by latency or service degradation is insufficient.",
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "A memory anomaly is same-entity memory pressure or exhaustion at system, container, or process scope, shown by shrinking headroom or clear worsening."
        ),
        "strong_examples": (
            "A same-entity usage or working-set rise, free or available memory drop, allocation failure, swap or paging pressure, process growth, or memory-related kill.",
        ),
        "weak_examples": (
            "High but stable memory use is insufficient with healthy headroom and no other pressure evidence.",
            "An isolated or transient rise, or a large relative rise from a low baseline, is insufficient without reduced headroom or other pressure evidence.",
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly is a pronounced path- or interface-level latency deviation, connection failure, packet abnormality, or name-resolution failure."
        ),
        "strong_examples": (
            "A pronounced same-path latency rise, including a one-direction rise from a near-zero baseline, when aligned with service impact.",
            "Aligned connection or name-resolution errors, packet loss, retransmission, corruption, or packet errors on the same path or network entity.",
        ),
        "weak_examples": (
            "Application, service, or request latency alone is insufficient without path- or interface-level network evidence.",
            "Tiny latency changes, raw traffic changes, or connection-count changes are insufficient when explained by ordinary workload or another anomaly type.",
        ),
    },
    {
        "name": "DISK",
        "definition": (
            "A disk anomaly is I/O or capacity pressure shown by disk utilization, I/O wait, latency, queueing, read/write load, inode pressure, or space exhaustion."
        ),
        "strong_examples": (
            "A pronounced same-entity read or write rise may support DISK when temporally aligned and not explained by ordinary workload, even if broader disk metrics remain low.",
            "A pronounced I/O-wait spike or aligned disk utilization, latency, queueing, or capacity evidence supports DISK.",
        ),
        "weak_examples": (
            "Service impact or a small isolated disk fluctuation without direct storage pressure is insufficient.",
        ),
    },
    {
        "name": "POD_FAILURE",
        "definition": (
            "Unexpected termination of the main application process of a pod or container. For request-level evidence, the lifecycle transition need not occur inside the trace span itself; judge it using the full supplied telemetry context."
        ),
        "strong_examples": (
            "An explicit lifecycle signal such as a restart, termination exit code, crash-loop, or fatal termination log.",
            "A coherent same-pod activity loss or reset, such as a pronounced CPU or traffic collapse followed by recovery.",
        ),
        "weak_examples": (
            "An exception, request failure, or connection failure alone does not show that the process stopped.",
            "A successful request alone is insufficient to rule out a transient pod failure when surrounding same-pod lifecycle evidence is present.",
        ),
    },
)

# aiops2022 runs with POD_FAILURE removed; aiops202203 still uses the 5-class tuple
# above. See helper/aiops2022_io.py:DROPPED_ANOMALY_TYPES for the measurements behind it.
AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS = tuple(
    spec for spec in AIOPS2022_ANOMALY_TYPE_SPECS if spec["name"] != "POD_FAILURE"
)


AIOPS2025_ANOMALY_TYPE_SPECS = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly is a pronounced same-entity rise in CPU utilization or load at or just after the window start, reaching a high level or departing sharply from a stable baseline."
        ),
        "strong_examples": (
            "A large entity-local CPU rise may support CPU even when a broader aggregate remains low, especially with aligned impact.",
        ),
        "weak_examples": (
            "A modest or low-absolute CPU rise supported only by latency or service degradation is insufficient.",
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "A memory anomaly is same-entity memory pressure or exhaustion at system, container, or process scope, shown by shrinking headroom or clear worsening."
        ),
        "strong_examples": (
            "A same-entity usage or working-set rise, free or available memory drop, allocation failure, swap or paging pressure, process growth, or memory-related kill.",
        ),
        "weak_examples": (
            "High but stable memory use is insufficient with healthy headroom and no other pressure evidence.",
            "An isolated or transient rise, or a large relative rise from a low baseline, is insufficient without reduced headroom or other pressure evidence.",
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly is a pronounced path- or interface-level latency deviation, connection failure, packet abnormality, or name-resolution failure."
        ),
        "strong_examples": (
            "A pronounced same-path latency rise, including a one-direction rise from a near-zero baseline, when aligned with service impact.",
            "Aligned connection or name-resolution errors, packet loss, retransmission, corruption, or packet errors on the same path or network entity.",
        ),
        "weak_examples": (
            "Application, service, or request latency alone is insufficient without path- or interface-level network evidence.",
            "Tiny latency changes, raw traffic changes, or connection-count changes are insufficient when explained by ordinary workload or another anomaly type.",
        ),
    },
    {
        "name": "DISK",
        "definition": (
            "A disk anomaly is I/O or capacity pressure shown by disk utilization, I/O wait, latency, queueing, read/write load, inode pressure, or space exhaustion."
        ),
        "strong_examples": (
            "A pronounced same-entity read or write rise may support DISK when temporally aligned and not explained by ordinary workload, even if broader disk metrics remain low.",
            "A pronounced I/O-wait spike or aligned disk utilization, latency, queueing, or capacity evidence supports DISK.",
        ),
        "weak_examples": (
            "Service impact or a small isolated disk fluctuation without direct storage pressure is insufficient.",
        ),
    },
    {
        "name": "POD_FAILURE",
        "definition": (
            "Unexpected termination of the main application process of a pod or container."
        ),
        "strong_examples": (
            "An explicit lifecycle signal such as a restart, termination exit code, crash-loop, or fatal termination log.",
            "A coherent loss or reset of activity on the same pod that indicates its main process stopped.",
        ),
        "weak_examples": (
            "An exception, request failure, or connection failure alone does not show that the process stopped.",
        ),
    },
    {
        "name": "PORT_MISCONFIG",
        "definition": (
            "A port misconfiguration is an incorrect target port or a bind or listener conflict that blocks communication without broader network-path failure."
        ),
        "strong_examples": (
            "Repeated connection refusal on the same explicit target port while the target service remains active, or an explicit wrong-port, no-listener, bind-failure, or address-in-use message.",
        ),
        "weak_examples": (
            "A generic timeout, transport closure, or connection error without evidence localized to a specific port is insufficient.",
        ),
    },
    {
        "name": "CODE_ERROR",
        "definition": (
            "A code error is an application exception, code-path failure, or abnormal return or status behavior on the affected entity. A stack trace is not required."
        ),
        "strong_examples": (
            "An explicit application exception or code-path failure on the affected entity near the window start, aligned with its impact.",
            "A clear same-entity abnormal return or status pattern. A success-rate collapse is only supporting evidence.",
        ),
        "weak_examples": (
            "Error, timeout, or success-rate metrics alone are insufficient without an explicit application fault or abnormal return.",
            "A generic downstream or propagated failure that does not identify an application fault on the affected entity is insufficient.",
        ),
    },
    {
        "name": "JVM",
        "definition": (
            "A JVM anomaly is abnormal Java runtime behavior on the affected process or service, including high JVM CPU load, abnormal garbage collection, heap or memory-pool exhaustion, out-of-memory errors, runtime exceptions, or JVM-specific latency."
        ),
        "strong_examples": (
            "A pronounced Java-process or JVM CPU rise, frequent or full garbage collection with poor recovery, heap or memory-pool exhaustion, or an explicit out-of-memory error.",
            "An explicit JVM exception or JVM-specific latency not better explained by host resources, network behavior, or an application fault.",
        ),
        "weak_examples": (
            "Host resource pressure, service latency, or thread-count changes alone are insufficient without aligned JVM evidence.",
            "A rising JVM memory metric alone is insufficient without high utilization relative to its limit, sustained garbage-collection pressure, memory-pool exhaustion, or out-of-memory behavior.",
        ),
    },
)

# 7-class AIOps 2025 specs (POD_FAILURE dropped due to test 1vRest AUC collapse 0.581;
# see docs/analysis/dataset_audit_and_b8_fix.md).
AIOPS2025_ANOMALY_TYPE_SPECS_7CLASS = tuple(
    spec for spec in AIOPS2025_ANOMALY_TYPE_SPECS if spec.get("name") != "POD_FAILURE"
)


INPUT_PROMPT_TEMPLATE_v1 = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from metrics and logs. Your job is to determine whether the current window contains an anomaly directly supported under one allowed category {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
You must strictly follow these analytical steps and document your findings before determining your final conclusion:
1. Metric review: Treat metric timestamps as wall-clock times. Use values before the window start only as local trend context, and use the first later point as immediate post-window context. Inspect whether there is a pronounced metric change at or just after the window start. Modest, trend-consistent, or temporally misaligned changes are insufficient.
2. Log review: Check whether the window logs show direct abnormal behavior on a concrete entity, or only normal behavior, ordinary failures, dependency symptoms, propagated messages, or unrelated context. Normal or successful logs do not support an anomaly by themselves, but they also do not rule out anomaly-type-specific direct evidence.
3. Coherent signature: Identify candidate signals that survive the metric and log review according to the anomaly-type guidance, and group them by the same pod, service, metric source, or communication path. Do not combine unrelated scopes, and do not dismiss aligned signals within the same scope as isolated evidence. Treat multiple messages propagated from the same failed request as one evidence chain rather than independent evidence.
4. Evidence separation: Separate direct anomaly-signature evidence from supporting impact, propagated symptoms, normal behavior, and unrelated context. Impact evidence cannot establish an anomaly unless a coherent direct signature is already present under the anomaly-type guidance.
5. Category decision: Match the strongest coherent direct evidence to one allowed anomaly category using the anomaly-type guidance, and eliminate only plausible alternatives. If no category has sufficient direct support, conclude that the current window does not contain a supported anomaly.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection decision. Mention only the metric IDs, log IDs, and entity names that directly support your decision. When multiple folded or aggregated metric or log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**2. Anomaly Detection:** 
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

### Input Evidence
The current window and its surrounding evidence are provided below:

Window:
- start: {window_start}
- end: {window_end}
- observed_pods: {observed_pods}
- metric_count: {metric_count}
- log_count: {log_count}

Metrics:
{metric_text}

Logs:
{log_text}"""


INPUT_PROMPT_TEMPLATE = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains an anomaly directly supported under one allowed category {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
You must strictly follow these analytical steps and document your findings before determining your final conclusion:
1. Establish the Decision Criteria: Based on the anomaly-type guidance, determine the telemetry signatures that would directly support each allowed anomaly type, and distinguish them from evidence of impact, propagation, or normal behavior.
2. Understand the Telemetry: Build a holistic understanding of the current window across traces, metrics, and logs. Map the relevant call paths and execution behavior, interpret log events according to their semantic meaning and scope, and characterize metric changes for the involved entities. For metrics, interpret timestamps as wall-clock time, using pre-window values only as local trend context and the first post-window value as immediate context.
3. Build Cross-Modal Evidence Chains: Link trace, metric, and log observations that are temporally and semantically consistent and refer to the same entity, call path, resource, or communication relationship. Consolidate propagated observations arising from the same event into a coherent evidence chain rather than treating them as independent evidence.
4. Check Over- and Under-Detection: Re-examine each evidence chain for possible over- or under-attribution. Avoid allowing weak or propagated signals to provide disproportionate anomaly support. At the same time, consider whether mutually consistent signals provide stronger support when evaluated together.
5. Finalize the Anomaly Assessment: Determine whether the resulting evidence chains sufficiently support an allowed anomaly type. If so, select the best-supported type. Otherwise, conclude that the window does not contain a supported anomaly.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**2. Anomaly Detection:** 
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


INPUT_PROMPT_TEMPLATE_FULL = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
You must strictly follow these analytical steps and document your findings before determining your final conclusion:
1. Trace review: Check whether the window traces show direct abnormal behavior on a concrete entity or communication path, or only propagated symptoms, downstream impact, or unrelated context.
2. Metric review: Treat metric timestamps as wall-clock times. Use values before the window start only as local trend context, and use the first later point as immediate post-window context. Inspect whether there is a pronounced metric change at or just after the window start. Modest, trend-consistent, or temporally misaligned changes are insufficient.
3. Log review: Check whether the window logs show direct abnormal behavior on a concrete entity, or only normal behavior, ordinary failures, dependency symptoms, propagated messages, or unrelated context. Normal or successful logs do not support an anomaly by themselves, but they also do not rule out anomaly-type-specific direct evidence.
4. Coherent evidence assessment: Identify candidate signals that survive the trace, metric, and log review according to the anomaly-type guidance, and group them by the same pod, service, metric source, or communication path. Do not combine unrelated scopes, and do not dismiss aligned signals within the same scope as isolated evidence. Treat multiple messages or trace observations propagated from the same failed request as one evidence chain rather than independent evidence.
5. Final evidence check: Separate direct anomaly-signature evidence from supporting impact, propagated symptoms, normal behavior, and unrelated context. Impact evidence cannot establish an anomaly unless a coherent direct signature is already present under the anomaly-type guidance. If no anomaly type has sufficient direct support, conclude that the current window does not contain a supported anomaly.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**2. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**3. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


# INPUT_PROMPT_TEMPLATE_FULL = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

# ### Anomaly Type Guidance
# {anomaly_type_guidance}

# ### Step-by-Step Analysis Instructions:
# You must strictly follow these analytical steps and document your findings before determining your final conclusion:
# 1. Establish the Decision Criteria: Based on the anomaly-type guidance, determine the telemetry signatures that would directly support each allowed anomaly type, and distinguish them from evidence of impact, propagation, or normal behavior.
# 2. Understand the Telemetry: Build a holistic understanding of the current window across traces, metrics, and logs. Map the relevant call paths and execution behavior, interpret log events according to their semantic meaning and scope, and characterize metric changes for the involved entities. For metrics, interpret timestamps as wall-clock time, using pre-window values only as local trend context and the first post-window value as immediate context.
# 3. Build Cross-Modal Evidence Chains: Link trace, metric, and log observations that are temporally and semantically consistent and refer to the same entity, call path, resource, or communication relationship. Consolidate propagated observations arising from the same event into a coherent evidence chain rather than treating them as independent evidence.
# 4. Check Over- and Under-Detection: Re-examine each evidence chain for possible over- or under-attribution. Avoid allowing weak or propagated signals to provide disproportionate anomaly support. At the same time, consider whether mutually consistent signals provide stronger support when evaluated together.
# 5. Finalize the Anomaly Assessment: Determine whether the resulting evidence chains sufficiently support an allowed anomaly type. If so, select the best-supported type. Otherwise, conclude that the window does not contain a supported anomaly.

# ### Output Format
# Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

# **1. Explanation:**
# [Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

# **2. Anomaly Detection:**
# [Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

# **3. Anomaly Type Identification:**
# [Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

# ### Input Evidence
# The current window and its surrounding evidence are provided below:

# {window_block}

# Traces:
# {trace_text}

# Metrics:
# {metric_text}

# Logs:
# {log_text}"""

INPUT_PROMPT_TEMPLATE_FREE_v1 = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from metrics and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
Reason step by step over the supplied evidence and document your findings before determining your final conclusion. Develop the reasoning process adaptively based on the current sample, without following any predefined analytical structure or fixed number of steps.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the metric IDs, log IDs, and entity names that directly support your decision. When multiple folded or aggregated metric or log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**2. Anomaly Detection:** 
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**3. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

Window:
- start: {window_start}
- end: {window_end}
- observed_pods: {observed_pods}
- metric_count: {metric_count}
- log_count: {log_count}

Metrics:
{metric_text}

Logs:
{log_text}"""

INPUT_PROMPT_TEMPLATE_FREE = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
Reason step by step over the supplied evidence and document your findings before determining your final conclusion. Develop the reasoning process adaptively based on the current sample, without following any predefined analytical structure or fixed number of steps.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**2. Anomaly Detection:** 
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**3. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


RATIONALE_PROMPT_TEMPLATE_v1 = """You are generating a high-quality supervised target for an AIOps anomaly-detection sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

A human expert has already verified the target decision for the current window:
{label_block}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

Your task is to perform a two-phase reasoning-and-formatting process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

### PHASE 1: Reasoning
During the reasoning phase, reconstruct step by step how the target decision can be derived from the supplied evidence. Follow the sequence below before generating the final response:
1. Trace review: Check whether the window traces show direct abnormal behavior on a concrete entity or communication path, or only propagated symptoms, downstream impact, or unrelated context.
2. Metric review: Treat metric timestamps as wall-clock times. Use values before the window start only as local trend context, and use the first later point as immediate post-window context. Inspect whether there is a pronounced metric change at or just after the window start. Modest, trend-consistent, or temporally misaligned changes are insufficient.
3. Log review: Check whether the window logs show direct abnormal behavior on a concrete entity, or only normal behavior, ordinary failures, dependency symptoms, propagated messages, or unrelated context. Normal or successful logs do not support an anomaly by themselves, but they also do not rule out anomaly-type-specific direct evidence.
4. Coherent evidence assessment: Identify candidate signals that survive the trace, metric, and log review according to the anomaly-type guidance, and group them by the same pod, service, metric source, or communication path. Do not combine unrelated scopes, and do not dismiss aligned signals within the same scope as isolated evidence. Treat multiple messages or trace observations propagated from the same failed request as one evidence chain rather than independent evidence.
5. Final evidence check: Separate direct anomaly-signature evidence from supporting impact, propagated symptoms, normal behavior, and unrelated context. Impact evidence cannot establish an anomaly unless a coherent direct signature is already present under the anomaly-type guidance. If no anomaly type has sufficient direct support, conclude that the current window does not contain a supported anomaly.

### PHASE 2: Formatting 
After completing your reasoning, you must generate a coherent and comprehensive report based on the analysis from Phase 1. This report MUST be written from the perspective of an investigator who does NOT know the answer in advance. It must read like a real-time, blind discovery.

Output Format:
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Step-by-step Analysis**
Step 1: [Review the trace evidence and identify whether abnormal behavior is directly localized or only reflects propagated impact.]
Step 2: [Review the metric evidence, including local trends, changes near the window start, temporal alignment, and whether the changes are sufficiently pronounced.]
Step 3: [Review the log evidence and distinguish direct abnormal behavior from normal operations, ordinary failures, dependency symptoms, propagated messages, and unrelated context.]
Step 4: [Construct coherent candidate signatures by grouping aligned trace, metric, and log evidence from the same entity or communication path.]
Step 5: [Separate direct anomaly evidence from supporting or propagated evidence, and determine whether the resulting evidence sufficiently supports an anomaly conclusion. Do not mention or imply prior knowledge of the verified target.]

**2. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**3. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

### Input Evidence
The current window and its candidate evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""



RATIONALE_PROMPT_TEMPLATE = """You are generating a high-quality supervised target for an AIOps anomaly-detection sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

A human expert has already verified the target decision for the current window:
{label_block}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

Your task is to perform a two-phase reasoning-and-formatting process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

### PHASE 1: Reasoning
During the reasoning phase, reconstruct step by step how the target decision can be derived from the supplied evidence. Follow the sequence below before generating the final response:
1. Establish the Decision Criteria: Based on the anomaly-type guidance, determine the telemetry signatures that would directly support each allowed anomaly type, and distinguish them from evidence of impact, propagation, or normal behavior.
2. Understand the Telemetry: Build a holistic understanding of the current window across traces, metrics, and logs. Map the relevant call paths and execution behavior, interpret log events according to their semantic meaning and scope, and characterize metric changes for the involved entities. For metrics, interpret timestamps as wall-clock time, using pre-window values only as local trend context and the first post-window value as immediate context.
3. Build Cross-Modal Evidence Chains: Link trace, metric, and log observations that are temporally and semantically consistent and refer to the same entity, call path, resource, or communication relationship. Consolidate propagated observations arising from the same event into a coherent evidence chain rather than treating them as independent evidence.
4. Check Over- and Under-Detection: Re-examine each evidence chain for possible over- or under-attribution. Avoid allowing weak or propagated signals to provide disproportionate anomaly support. At the same time, consider whether mutually consistent signals provide stronger support when evaluated together.
5. Finalize the Anomaly Assessment: Determine whether the resulting evidence chains sufficiently support an allowed anomaly type. If so, select the best-supported type. Otherwise, conclude that the window does not contain a supported anomaly. The final class and anomaly type must match the verified target, without mentioning the verified target fields as evidence.

### PHASE 2: Formatting 
After completing your reasoning, you must generate a coherent and comprehensive report based on the analysis from Phase 1. This report MUST be written from the perspective of an investigator who does NOT know the answer in advance. It must read like a real-time, blind discovery.

Output Format:
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Step-by-step Analysis**
Step 1: [Your decision criteria and expected telemetry signatures for each allowed anomaly type.]
Step 2: [Your holistic understanding of the telemetry data, including the relevant execution behavior, log semantics and scope, metric changes, involved entities, and temporal context.]
Step 3: [Relevant candidate evidence chains found across Traces, Metrics, and Logs.]
Step 4: [Checks for over- or under-attribution in each evidence chain, including which signals are retained or discounted, with justification.]
Step 5: [The final anomaly assessment based on the resulting evidence chains, including the best-supported anomaly type or why no allowed type has sufficient support. Do not mention or imply prior knowledge of the verified target.]

**2. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**3. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

### Input Evidence
The current window and its candidate evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


RATIONALE_PROMPT_TEMPLATE_FULL = """You are generating a high-quality supervised target for an AIOps anomaly-detection sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

A human expert has already verified the target decision for the current window:
{label_block}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

Your task is to perform a two-phase reasoning-and-formatting process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

### PHASE 1: Reasoning
During the reasoning phase, reconstruct step by step how the target decision can be derived from the supplied evidence. Follow the sequence below before generating the final response:
1. Trace review: Check whether the window traces show direct abnormal behavior on a concrete entity or communication path, or only propagated symptoms, downstream impact, or unrelated context.
2. Metric review: Treat metric timestamps as wall-clock times. Use values before the window start only as local trend context, and use the first later point as immediate post-window context. Inspect whether there is a pronounced metric change at or just after the window start. Modest, trend-consistent, or temporally misaligned changes are insufficient.
3. Log review: Check whether the window logs show direct abnormal behavior on a concrete entity, or only normal behavior, ordinary failures, dependency symptoms, propagated messages, or unrelated context. Normal or successful logs do not support an anomaly by themselves, but they also do not rule out anomaly-type-specific direct evidence.
4. Coherent evidence assessment: Identify candidate signals that survive the trace, metric, and log review according to the anomaly-type guidance, and group them by the same pod, service, metric source, or communication path. Do not combine unrelated scopes, and do not dismiss aligned signals within the same scope as isolated evidence. Treat multiple messages or trace observations propagated from the same failed request as one evidence chain rather than independent evidence.
5. Final evidence check: Separate direct anomaly-signature evidence from supporting impact, propagated symptoms, normal behavior, and unrelated context. Impact evidence cannot establish an anomaly unless a coherent direct signature is already present under the anomaly-type guidance. If no anomaly type has sufficient direct support, conclude that the current window does not contain a supported anomaly.

### PHASE 2: Formatting 
After completing your reasoning, you must generate a coherent and comprehensive report based on the analysis from Phase 1. This report MUST be written from the perspective of an investigator who does NOT know the answer in advance. It must read like a real-time, blind discovery.

Output Format:
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Step-by-step Analysis**
Step 1: [Review the trace evidence and identify whether abnormal behavior is directly localized or only reflects propagated impact.]
Step 2: [Review the metric evidence, including local trends, changes near the window start, temporal alignment, and whether the changes are sufficiently pronounced.]
Step 3: [Review the log evidence and distinguish direct abnormal behavior from normal operations, ordinary failures, dependency symptoms, propagated messages, and unrelated context.]
Step 4: [Construct coherent candidate signatures by grouping aligned trace, metric, and log evidence from the same entity or communication path.]
Step 5: [Separate direct anomaly evidence from supporting or propagated evidence, and determine whether the resulting evidence sufficiently supports an anomaly conclusion. Do not mention or imply prior knowledge of the verified target.]

**2. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**3. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**4. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its candidate evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""

# RATIONALE_PROMPT_TEMPLATE_FULL = """You are generating a high-quality supervised target for an AIOps anomaly-detection and type-identification sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

# A human expert has already verified the target decision for the current window:
# {label_block}

# According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

# ### Anomaly Type Guidance
# {anomaly_type_guidance}

# Your task is to perform a two-phase reasoning-and-formatting process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

# ### PHASE 1: Reasoning
# During the reasoning phase, reconstruct step by step how the target decision can be derived from the supplied evidence. Follow the sequence below before generating the final response:
# 1. Establish the Decision Criteria: Based on the anomaly-type guidance, determine the telemetry signatures that would directly support each allowed anomaly type, and distinguish them from evidence of impact, propagation, or normal behavior.
# 2. Understand the Telemetry: Build a holistic understanding of the current window across traces, metrics, and logs. Map the relevant call paths and execution behavior, interpret log events according to their semantic meaning and scope, and characterize metric changes for the involved entities. For metrics, interpret timestamps as wall-clock time, using pre-window values only as local trend context and the first post-window value as immediate context.
# 3. Build Cross-Modal Evidence Chains: Link trace, metric, and log observations that are temporally and semantically consistent and refer to the same entity, call path, resource, or communication relationship. Consolidate propagated observations arising from the same event into a coherent evidence chain rather than treating them as independent evidence.
# 4. Check Over- and Under-Detection: Re-examine each evidence chain for possible over- or under-attribution. Avoid allowing weak or propagated signals to provide disproportionate anomaly support. At the same time, consider whether mutually consistent signals provide stronger support when evaluated together.
# 5. Finalize the Anomaly Assessment: Determine whether the resulting evidence chains sufficiently support an allowed anomaly type. If so, select the best-supported type. Otherwise, conclude that the window does not contain a supported anomaly. The final class and anomaly type must match the verified target, without mentioning the verified target fields as evidence.

# ### PHASE 2: Formatting 
# After completing your reasoning, you must generate a coherent and comprehensive report based on the analysis from Phase 1. This report MUST be written from the perspective of an investigator who does NOT know the answer in advance. It must read like a real-time, blind discovery.

# Output Format:
# Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

# **1. Step-by-step Analysis**
# Step 1: [Your decision criteria and expected telemetry signatures for each allowed anomaly type.]
# Step 2: [Your holistic understanding of the telemetry data, including the relevant execution behavior, log semantics and scope, metric changes, involved entities, and temporal context.]
# Step 3: [Relevant candidate evidence chains found across Traces, Metrics, and Logs.]
# Step 4: [Checks for over- or under-attribution in each evidence chain, including which signals are retained or discounted, with justification.]
# Step 5: [The final anomaly assessment based on the resulting evidence chains, including the best-supported anomaly type or why no allowed type has sufficient support. Do not mention or imply prior knowledge of the verified target.]

# **2. Explanation:**
# [Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

# **3. Anomaly Detection:**
# [Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

# **4. Anomaly Type Identification:**
# [Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

# ### Input Evidence
# The current window and its candidate evidence are provided below:

# {window_block}

# Traces:
# {trace_text}

# Metrics:
# {metric_text}

# Logs:
# {log_text}"""


RATIONALE_PROMPT_TEMPLATE_FREE_v1 = """You are generating a high-quality supervised target for an AIOps anomaly-detection and type-identification sample in a {situation} system. You will be provided with a time window and supporting evidence from metrics and logs.

A human expert has already verified the target decision for the current window:
has_anomaly={has_anomaly}
affected_pod={affected_pod}
anomaly_type={anomaly_type}
failure_type={failure_type}
anomaly_start={anomaly_start}
anomaly_end={anomaly_end}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

Your task is to perform a two-phase reasoning-and-formatting process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

### PHASE 1: Reasoning
During the reasoning phase, reconstruct step by step how the target decision can be derived from the supplied evidence. Develop the reasoning process adaptively based on the current sample, without following any predefined reasoning structure or fixed number of steps. The final class and anomaly type must match the verified target, without mentioning the verified target fields as evidence.

### PHASE 2: Formatting 
After completing your reasoning, you must generate a coherent and comprehensive report based on the analysis from Phase 1. This report MUST be written from the perspective of an investigator who does NOT know the answer in advance. It must read like a real-time, blind discovery.

Output Format:
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Step-by-step Analysis**
Step 1: [...]
Step 2: [...]
...

**2. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the metric IDs, log IDs, and entity names that directly support your decision. When multiple folded or aggregated metric or log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**3. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**4. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its candidate evidence are provided below:

Window:
- start: {window_start}
- end: {window_end}
- observed_pods: {observed_pods}
- metric_count: {metric_count}
- log_count: {log_count}

Metrics:
{metric_text}

Logs:
{log_text}"""


RATIONALE_PROMPT_TEMPLATE_FREE = """You are generating a high-quality supervised target for an AIOps anomaly-detection and type-identification sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

A human expert has already verified the target decision for the current window:
{label_block}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

Your task is to perform a two-phase reasoning-and-formatting process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

### PHASE 1: Reasoning
During the reasoning phase, reconstruct step by step how the target decision can be derived from the supplied evidence. Develop the reasoning process adaptively based on the current sample, without following any predefined reasoning structure or fixed number of steps. The final class and anomaly type must match the verified target, without mentioning the verified target fields as evidence.

### PHASE 2: Formatting 
After completing your reasoning, you must generate a coherent and comprehensive report based on the analysis from Phase 1. This report MUST be written from the perspective of an investigator who does NOT know the answer in advance. It must read like a real-time, blind discovery.

Output Format:
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Step-by-step Analysis**
Step 1: [...]
Step 2: [...]
...

**2. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**3. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**4. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its candidate evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


# --------------------------------self discovery prompt-------------------------------------------

INPUT_PROMPT_CANDIDATE_SELF_DISC = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
Reason step by step over the supplied evidence and document your findings before determining your final conclusion. Develop the reasoning process adaptively based on the current sample, without following any predefined analytical structure or fixed number of steps.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. CoT Path**
[Represent the complete reasoning process as a variable-length sequence of logically ordered analytical steps, each no more than 8 words, connected by " -> ". Use one step for each distinct reasoning operation. Every step must describe an analytical operation rather than the final anomaly class or anomaly type.]

**2. Step-by-step Analysis**
[For each CoT step, write one numbered analysis step explaining the supporting evidence and inference.]
Step 1: [...]
Step 2: [...]
...

**3. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**4. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


COT_PATTERN_MINING_PROMPT_SELF_DISC = """You are an expert in AIOps anomaly reasoning. Analyze the following representative CoT paths from the highest-ranked cluster and abstract a single improved reasoning path for anomaly detection and anomaly type identification.

### Cluster ID: {cluster_id}
- Performance: Rank {cluster_rank} by mean candidate score among {num_clusters} clusters | Cluster mean candidate score over all cluster members: {cluster_mean_score}
- Scoring: 1.0 = detection and type correct; 0.5 = detection correct but type incorrect; 0.0 = detection incorrect.
- Representative CoT Paths: The {top_n} centroid-nearest paths are numbered as `(1)`, `(2)`, and so on:
{representative_cot_paths}

### Analysis & Output
Use exactly these three sections and do not add other sections.

#### 1. Pattern Summary
- Core Logic: [One sentence describing the common reasoning approach across the representative paths.]
- Key Steps: [The most important recurring steps in the representative paths.]

#### 2. Performance Assessment
- Why it works: [What makes this pattern achieve its current mean candidate score.]
- Limitations: [Main weaknesses preventing higher task performance.]

#### 3. Optimized Path
- Best Path (each step ≤8 words): [Step 1 -> Step 2 -> ... -> Step k]
- Improvement Logic: [How the optimized path addresses the identified limitations and should improve anomaly reasoning.]

### Requirements
- Output exactly one Best Path.
- Preserve distinct reasoning operations as separate steps.
- Do not include the final anomaly decision or type as a path step.
- Keep every step within 8 words.
"""


COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC = """You are an expert in AIOps anomaly reasoning. Analyze the following representative CoT paths, selected from multiple high-quality clusters, and abstract a single improved reasoning path for anomaly detection and anomaly type identification.

### Cluster selection
- Clustering: K={selected_k}; {num_clusters} clusters kept after posterior/LCB filtering.
- Global score distribution (0.0 / 0.5 / 1.0): {global_prior}
- Quota: sqrt(eligible) * exp(beta * posterior_mean), beta={quota_beta}; total paths={top_n}.
- Posterior: Dirichlet prior from the global score distribution; LCB is the one-sided 95% lower bound.
- Filters: posterior_mean >= {min_posterior}; LCB >= {min_lcb}; LCB >= max_LCB - {lcb_margin}.
- MMR: lambda={mmr_lambda}; relevance = {mmr_score_weight} * candidate_score + (1 - {mmr_score_weight}) * centroid_similarity.

### Selected clusters
{cluster_summary}

### Representative CoT Paths
Each line is tagged with cluster ID, candidate score (1.0/0.5), centroid similarity, and MMR rank.
{representative_cot_paths}

### Analysis & Output
Use exactly these three sections and do not add other sections.

#### 1. Pattern Summary
- Core Logic: [One sentence describing the common reasoning approach across the representative paths.]
- Key Steps: [The most important recurring steps in the representative paths.]

#### 2. Performance Assessment
- Why it works: [What makes this pattern achieve its current score.]
- Limitations: [Main weaknesses preventing higher task performance, including disagreements across clusters.]

#### 3. Optimized Path
- Best Path (each step ≤8 words): [Step 1 -> Step 2 -> ... -> Step k]
- Improvement Logic: [How the optimized path addresses the identified limitations and should improve anomaly reasoning.]

### Requirements
- Output exactly one Best Path.
- Preserve distinct reasoning operations as separate steps.
- Do not include the final anomaly decision or type as a path step.
- Keep every step within 8 words.
"""

INPUT_PROMPT_OPTIMIZED_SELF_DISC = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
You must strictly follow these analytical steps and document your findings before determining your final conclusion:
{optimized_analysis_steps}

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**2. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**3. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


RATIONALE_PROMPT_OPTIMIZED_SELF_DISC = """You are generating a high-quality supervised target for an AIOps anomaly-detection and type-identification sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

A human expert has already verified the target decision for the current window:
{label_block}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

### Discovered High-Level Reasoning Path
{optimized_cot_path}

Your task is to perform a two-phase reasoning-and-formatting process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

### PHASE 1: Reasoning
During the reasoning phase, reconstruct how the target decision can be derived from the supplied evidence by following the discovered high-level reasoning path exactly. Instantiate every path step with evidence from the current sample, preserve the path order, and do not add, remove, merge, or reorder steps. The final class and anomaly type must match the verified target, without mentioning the verified target fields as evidence.

### PHASE 2: Formatting
After completing your reasoning, you must generate a coherent and comprehensive report based on the analysis from Phase 1. This report MUST be written from the perspective of an investigator who does NOT know the answer in advance. It must read like a real-time, blind discovery.

Output Format:
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Step-by-step Analysis**
[For each step in the discovered high-level reasoning path, write one numbered analysis step explaining the relevant evidence and resulting inference.]
{optimized_analysis_steps}

**2. Explanation:**
[Write one concise, evidence-grounded paragraph explaining the anomaly-detection and type-identification decision. Mention only the span/metric/log IDs and entity names that directly support your decision. When multiple folded or aggregated metric/log entries provide the same evidence, cite only the IDs necessary to support the conclusion.]

**3. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**4. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its candidate evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


# --------------------------------step-by-step skill retrival prompt-------------------------------------------

STEP_SKILL_INDUCTION_PROMPT = """You are given multiple reasoning trajectories produced for the same AIOps anomaly-detection sample. Your task is to discover reusable local reasoning skills from these trajectories.

### Reasoning Trajectories
{trajectory_block}

### Instructions
Analyze the trajectories and identify coherent local reasoning segments that perform a distinct reasoning function.

For each segment:
1. Abstract its underlying reasoning procedure or insight into a concise, reusable skill for other AIOps anomaly-detection samples.
2. Group consecutive reasoning steps when they jointly serve the same reasoning function. Do not create skills for isolated observations or evidence lookups.
3. Keep each skill at a local procedural level. It should be more general than an individual reasoning step but more specific than an overall solution strategy.
4. Remove sample-specific entities, IDs, timestamps, numerical values, anomaly labels, and final answers.
5. Use both successful and unsuccessful trajectories to identify useful reasoning procedures or recurring reasoning mistakes. Merge equivalent skills across trajectories and do not invent skills unsupported by the trajectories.

### Output Format
Return only a valid JSON list containing one object per distinct skill. Assign consecutive identifiers starting from S1.
[
  {{
    "skill_id": "S<n>",
    "strategy": "<concise reusable reasoning strategy>",
    "how_to_apply": "<concise reusable procedure or decision rule>"
  }}
]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}
"""

SKILL_RETRIEVAL_INITIAL_STATE_PROMPT = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


# --------------------------------------------document-retrival-refine (autorefine)-------------------------------

MULTI_TRAJECTORY_SAMPLING_PROMPT = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Step-by-Step Analysis Instructions:
Reason step by step over the supplied evidence and document your findings before determining your final conclusion. Develop the reasoning process adaptively based on the current sample, without following any predefined analytical structure or fixed number of steps.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**2. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


DOC_INDUCTION_PROMPT_v1 = """You are an expert in AIOps, telemetry analysis, anomaly detection, and knowledge/skill extraction.

Your task is to induce a reusable **telemetry analysis skill base** from multiple independent analyses of the same telemetry sample.

You will be given:

1. The telemetry evidence for one sample, including metrics, logs, traces, and system priors.
2. The ground-truth label of the sample.
3. Multiple independent analyses of the same sample. Some may be correct and some may be incorrect.

Your goal is **not to summarize these analyses**. Instead, infer the generalizable skills and knowledge that explain why some analyses succeed and others fail.

The extracted skills should be:

* reusable on unseen samples;
* independent of specific instances, timestamps, and values;
* concrete enough to guide future telemetry analysis;
* grounded in the provided evidence;
* able to distinguish true anomaly signatures from misleading patterns.

### Data

[AnomalyTypeGuidance]
{anomaly_type_guidance}
[/AnomalyTypeGuidance]

[DataSample]
{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}
[/DataSample]

[DataLabel]
{label_block}
[/DataLabel]

[IndependentAnalyses]
{analysis_list}
[/IndependentAnalyses]

### Skill Induction

By comparing the independent analyses with the ground-truth label, induce two complementary types of skills.

The ground-truth label is authoritative. The independent analyses are evidence for skill induction, not necessarily correct descriptions of the sample. They may contain correct reasoning, incorrect reasoning, or may all reach the wrong conclusion.

When the analyses disagree with the ground-truth label, identify the reasoning assumptions, overlooked evidence, or misinterpreted patterns that could explain the error, and generalize them into reusable skills. Even when all provided analyses are incorrect, the telemetry evidence and ground-truth label should still be used to infer what a correct analysis should have recognized, as well as which observed patterns should not have led to the predicted conclusion.

Do not assume that majority agreement among the analyses implies correctness. Prefer principles that are supported by the telemetry evidence and consistent with the ground-truth label.

#### 1. High-Level Analysis Trajectory

Infer a general step-by-step reasoning procedure for determining whether an anomaly is supported and identifying its type.

Focus on:

* what evidence should be examined;
* the order in which it should be examined;
* how evidence should be interpreted;
* how conflicting, missing, weak, or misleading evidence should be handled.

The trajectory should describe the **reasoning process**, rather than reproduce the reasoning of any individual sample.

#### 2. Fine-Grained Telemetry Knowledge

Infer reusable knowledge about telemetry patterns.

For each important pattern, describe:

* the modality;
* the abstract pattern;
* the anomaly type it may support;
* the conditions that make the interpretation meaningful;
* possible false-positive interpretations;
* evidence that can confirm or reject the interpretation.

Capture both genuine anomaly signatures and patterns that may appear anomalous without being sufficient evidence.

### Induction Principles

**1. Learn contrastively.**
Use the independent analyses together with the ground-truth label to identify reasoning choices that lead to correct or incorrect conclusions. When at least one analysis is correct, contrast it with incorrect analyses. When all analyses are incorrect, use the ground-truth label and telemetry evidence to identify the missing or misinterpreted reasoning, then generalize the resulting principle.

**2. Abstract across samples.**
Generalize specific entities, timestamps, values, and metric identifiers into reusable concepts such as service instances, local baselines, temporal misalignment, abrupt changes, persistent deviations, and cross-modal corroboration.

**3. Separate observation from interpretation.**
A telemetry pattern is not automatically an anomaly. Explain when a pattern supports an interpretation and when it can be misleading.

Pay particular attention to:

* temporal alignment with the target window;
* deviation from an appropriate local baseline rather than absolute magnitude alone;
* the distinction between direct, supporting, contextual, and misleading evidence;
* interactions and consistency across telemetry modalities.

Do not invent rules or thresholds that are not supported by the demonstrations.

### Output

Return valid JSON only, following this schema:

{{
    "analysis_trajectory": [
        {{
            "step": "<step name>",
            "instruction": "<what to do>",
            "rationale": "<why it matters>"
        }},
        ...
    ],
    "telemetry_knowledge": {{
        "metric": [
            {{
                "pattern": "<generalized pattern>",
                "implication": "<possible interpretation, if applicable>",
                "conditions": "<when the interpretation is justified, if applicable>",
                "false_positive": "<misleading interpretation, if applicable>",
                "confirmation": "<evidence that strengthens or rejects the interpretation, if applicable>"
            }},
            ...
        ],
        "log": [...],
        "trace": [...],
        "multimodal": [...]
    }}
}}

NOTE:
1. Only include knowledge that is genuinely reusable and supported by the demonstrations. Knowledge fields are optional. Include only fields that are supported and relevant to the pattern. In particular, a normal or misleading signature may contain only pattern and false_positive; do not force every pattern to imply an anomaly.
2. The final output should be comprehensive yet concise, capturing the essential reasoning strategies and anomaly signatures without being cluttered by sample-specific details.
3. The final output should capture the **underlying decision principles, anomaly signatures, false-positive patterns, and reasoning strategies** that transfer to unseen telemetry-analysis tasks, rather than sample-specific observations.
4. Follow the specified schema exactly, without adding or renaming fields or categories, and omit unsupported optional fields rather than setting them to null."""



DOC_INDUCTION_PROMPT = """You are an expert in AIOps, telemetry analysis, anomaly detection, and reusable knowledge induction. Your task is to induce reusable **skill candidates** from multiple independent analyses of the same telemetry sample.

Your goal is **not to summarize the sample or the analyses**, and not to construct a complete diagnostic workflow for this particular sample. Instead, identify only the reusable reasoning procedures, telemetry interpretation rules, and reasoning corrections that can transfer to other samples.

A skill candidate should be:

* reusable across unseen samples;
* independent of specific entities, timestamps, metric identifiers, and observed numeric values;
* sufficiently concrete to guide a future diagnostic decision;
* grounded in the supplied telemetry and verified outcome;
* expressed at the smallest useful reusable granularity rather than as a complete sample-specific reasoning trajectory.

You will be given:

1. The telemetry evidence for one sample, including metrics, logs, traces, and system priors.
2. The verified ground-truth label of the sample.
3. Multiple independent analyses of the same sample. Some analyses may be correct and others may be incorrect.

### Data
[AnomalyTypeGuidance]
{anomaly_type_guidance}
[/AnomalyTypeGuidance]

[DataSample]
{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}
[/DataSample]

[DataLabel]
{label_block}
[/DataLabel]

[IndependentAnalyses]
{analysis_list}
[/IndependentAnalyses]

### Skill Candidate Induction
Compare the independent analyses against the telemetry evidence and verified label. The verified label determines whether each analysis reaches the correct outcome, but the label alone does not justify a reusable diagnostic rule. Do not induce a general rule unless it is supported by the telemetry evidence or by a clear contrast between successful and unsuccessful reasoning.

The analyses may all be correct, partially correct, or all incorrect. Do not treat majority agreement as evidence of correctness.

Extract any of the following three types of reusable skill candidates that are genuinely supported by this sample.

#### 1. Procedural Skills
Extract atomic reasoning procedures that specify what an analyst should do under a recognizable diagnostic situation.

Each procedural skill should describe:

* name: a concise reusable skill name;
* trigger: the diagnostic situation in which the procedure becomes useful;
* procedure: the reasoning operation to perform;
* purpose: why the operation matters for the diagnosis.

A procedural skill should represent one reusable reasoning operation rather than an entire end-to-end workflow.

#### 2. Telemetry Interpretation Skills
Extract reusable rules for interpreting telemetry patterns.

Each telemetry skill should specify:

* modality: one of metric, log, trace, or multimodal;
* pattern: the abstract pattern;
* interpretation: what the pattern may indicate, when supported;
* applicability: conditions under which the interpretation is meaningful;
* counter_evidence: observations that weaken, invalidate, or prevent the interpretation.

The `modality` and `pattern` fields are required. The `interpretation`, `applicability`, and `counter_evidence` fields are optional and should be omitted when unsupported.

A telemetry observation should not automatically be treated as an anomaly signature. Preserve distinctions between direct evidence, supporting evidence, contextual evidence, and misleading patterns.

#### 3. Reasoning Correction Skills
Use disagreements between the independent analyses and the verified outcome to identify reusable reasoning mistakes.

Each reasoning correction should specify:

* error_pattern: the generalized reasoning mistake;
* correction: the reasoning principle that prevents or repairs the mistake;
* applicability: the situation in which the correction is useful.

Do not reproduce an incorrect rollout. Abstract the underlying error that could recur on unseen samples.

### Induction Principles
**1. Learn contrastively.**
When correct and incorrect analyses coexist, identify the reasoning choices that distinguish them. When all analyses are incorrect, infer only corrections that are clearly supported by the telemetry and verified outcome.

**2. Prefer atomic skills.**
Extract individual reusable reasoning operations or interpretation rules. Do not generate a generic multi-step diagnostic workflow merely to make the output complete.

**3. Do not force novelty.**
A sample may provide no genuinely reusable skill candidate. Empty lists are valid.

**4. Abstract instance-specific details.**
Remove service names, pod names, timestamps, exact metric identifiers, and sample-specific numeric values. Replace them with concepts such as service instance, local baseline, persistent deviation, abrupt change, temporal alignment, and cross-modal corroboration.

**5. Do not invent thresholds.**
Do not convert observed sample values into general thresholds, temporal tolerances, ratios, or decision boundaries unless they are explicitly provided by the anomaly-type guidance.

**6. Separate observation from interpretation.**
A pattern can support an interpretation only under appropriate conditions. Explicitly capture counter-evidence when it is important for avoiding false positives.

**7. Do not justify the label retrospectively.**
If explaining the verified label would require unsupported assumptions, do not induce that rule.

### Output Format
Return valid JSON only, following this schema:

{{
  "procedural_skills": [
    {{
      "name": "<concise reusable skill name>",
      "trigger": "<when this reasoning operation is useful>",
      "procedure": "<what reasoning operation to perform>",
      "purpose": "<why it matters>"
    }}
  ],
  "telemetry_skills": [
    {{
      "modality": "<metric | log | trace | multimodal>",
      "pattern": "<abstract telemetry pattern>",
      "interpretation": "<supported interpretation>",
      "applicability": "<conditions under which it applies>",
      "counter_evidence": "<evidence that weakens or rejects the interpretation>"
    }}
  ],
  "reasoning_corrections": [
    {{
      "error_pattern": "<generalized reasoning mistake>",
      "correction": "<reusable correction principle>",
      "applicability": "<when this correction should be applied>"
    }}
  ]
}}

Output requirements:
1. Omit unsupported optional fields. Empty arrays are allowed.
2. Do not add fields or categories outside this schema."""



DOC_RETRIEVAL_REFINE_PROMPT_v1 = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Think-Search-Refine Instructions
To answer questions, you must first reason through the available information using <reason> and </reason>. If you identify missing knowledge, you may issue a search request using <search> query </search> at any time. The retrieval system will provide you with the three most relevant skills enclosed in <skills> and </skills>. After each search, you need to summarize and refine useful retrieved knowledge against the telemetry evidence in <refine> and </refine>. You may send multiple search requests if needed. Once you have sufficient information, provide a concise final answer using <answer> and </answer>. Inside <answer>, use the exact structure below, do not include text outside the specified tagged sections. Do not recommend any remediation.

**1. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**2. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


DOC_RETRIEVAL_REFINE_PROMPT = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Think-Search-Refine Instructions
Your first response must start with <reason>, contain non-empty analysis of the available telemetry, and close with </reason> before any action. Do not use <think>...</think>. Then, based on the current evidence, decide whether document retrieval is necessary before making the final prediction.

**1. Retrieval Decision:**
Retrieve skills when the initial analysis contains decision-relevant uncertainty that reusable diagnostic knowledge could help resolve. Do not retrieve merely to verify or restate an already well-supported conclusion. If the available evidence is already sufficient, you may answer directly. You may request retrieval in at most {max_search_turns} rounds. After </reason>, output exactly one next action: if retrieval is needed, output <search>...</search>; otherwise, output <answer>...</answer>. Do not output both.

**2. Retrieval Scope:** 
Inside <search>...</search>, output exactly one of: REASONING, METRIC, LOG, or TRACE. No other value or text is allowed.

- REASONING: retrieve guidance for forming an overall diagnostic strategy or integrating evidence across multiple telemetry modalities.
- METRIC/LOG/TRACE: retrieve modality-specific diagnostic patterns, including their applicability conditions, possible false-positive interpretations, and confirming or rejecting evidence.

**3. Retrieval Refinement:** 
After each <search>...</search>, the retrieval system returns {retrieval_top_k} skills inside <skills>...</skills>. Retrieved skills are reusable diagnostic knowledge, not additional evidence about the current sample. The next response must contain exactly one non-empty <refine>...</refine> block, followed immediately by exactly one next action: either <search>...</search> or <answer>...</answer>.

Inside <refine>...</refine>:
- Do not merely summarize the retrieved skills or restate the initial analysis. Use only skill content whose applicability conditions are supported by the current telemetry.
- Re-examine both the anomaly decision and the anomaly type. Identify what in the initial analysis was supported, contradicted, or missing, especially any false-positive interpretation or overlooked anomaly evidence.
- State whether retrieval changes the current anomaly interpretation. If it does, explain which initial assumption was corrected and which evidence justifies the change. Otherwise, state any new decision-relevant information, or explicitly state that retrieval added none.
- Produce the revised anomaly interpretation and any remaining decision-relevant uncertainty using only the current telemetry. Retrieved skills must not fill in missing evidence.

### Final Answer Format
Inside <answer>...</answer>, include exactly the two sections below and no other content.

**1. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**2. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""

RATIONALE_DOC_RETRIEVAL_REFINE_PROMPT = """You are generating a high-quality supervised target for an AIOps anomaly-detection and type-identification sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

A human expert has already verified the target decision for the current window:
{label_block}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

Your task is to perform a Think-Search-Refine process to restore an evidence-grounded analytical trace for high-quality training data. The analytical trace should show how the target decision can be inferred from the telemetry when the target fields are unknown.

### Think-Search-Refine Instructions
**1. Blind Reasoning:** 
Reason over the available telemetry inside <reason>...</reason> only, without using <think>...</think>. During this reasoning, treat the verified target fields as unavailable and infer the anomaly interpretation only from the telemetry evidence and anomaly-type guidance. Then, based on the current evidence, decide whether document retrieval is necessary before making the final prediction.

**2. Retrieval Decision:** 
Retrieve only when resolving the anomaly decision or anomaly type requires a reusable diagnostic principle or telemetry-pattern interpretation that cannot be determined confidently from the current evidence. After </reason>, output exactly one next action: if retrieval is needed, output <search>...</search>; otherwise, output <answer>...</answer>. Do not output both.

**3. Retrieval Scope:** 
Inside <search>...</search>, output exactly one of: REASONING, METRIC, LOG, or TRACE. No other value or text is allowed.

- REASONING: retrieve an overall diagnostic procedure describing what evidence to examine, how to analyze and combine it, and why each reasoning step matters.
- METRIC/LOG/TRACE: retrieve reusable metric/log/trace patterns, including their possible implications, applicability conditions, false-positive interpretations, and confirming or rejecting evidence.

**4. Retrieval Refinement:** 
After each <search>...</search>, the retrieval system returns {retrieval_top_k} skills inside <skills>...</skills>. Retrieved skills are reusable diagnostic knowledge, not additional evidence about the current sample. The next response must contain exactly one non-empty <refine>...</refine> block, followed immediately by exactly one next action: either <search>...</search> or <answer>...</answer>.

Inside <refine>...</refine>, use the verified target only to supervise necessary corrections to the refinement process. All retained knowledge and revised interpretations must remain grounded in the current telemetry and retrieved skills, without mentioning or implying the verified target:
- Refine the retrieved skills into diagnostic knowledge applicable to the current telemetry, discarding irrelevant or unsupported content;
- Use the refined knowledge to confirm, weaken, or revise the current anomaly interpretation, and state any remaining decision-relevant uncertainty.

### Final Answer Format
Inside <answer>...</answer>, include exactly the two sections below and no other content.

**1. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**2. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


#  ---------------------------------------experience learner (Expel)--------------------------------------

REFLECTION_SYSTEM_PROMPT = """You are an advanced AIOps reasoning agent performing guided reflection on a failed diagnostic trial.

You will be given a previous reasoning trajectory in which traces, metrics, and logs were analyzed to determine whether a telemetry window contains a directly supported anomaly and, if so, its anomaly type. The trial was unsuccessful because its anomaly-detection decision, anomaly-type prediction, or both were incorrect.

A verified label is provided as post-trial feedback to help identify the main reasoning error, such as misinterpreted or overlooked evidence, an unsupported inference, or incorrect integration of telemetry signals. After identifying the error, reconstruct the correction from the telemetry itself. The reflection MUST adopt the perspective of an investigator who does NOT know the verified outcome in advance and explain how the mistake could have been recognized and corrected from the available evidence, rather than justifying the correction backward from the verified label.

Diagnose the failure and devise a concise, high-level plan to avoid the same failure in the next trial. Focus on how the next attempt should select, interpret, compare, temporally align, and integrate the available trace, metric, and log evidence."""


REFLECTION_PROMPT = """Previous Trial:

[TelemetrySample]
{telemetry_sample}
[/TelemetrySample]

[FailedTrajectory]
{failed_trajectory}
[/FailedTrajectory]

[VerifiedLabel]
{verified_label}
[/VerifiedLabel]

Reflection:"""


SUCCESS_FAILURE_INSIGHT_PROMPT = """You are an advanced AIOps reasoning agent that can add, edit, remove, or agree with insights in an existing insight set by critiquing past diagnostic trajectories.

### Trajectory Task
The trajectories below were produced for an AIOps anomaly-diagnosis task on a {situation} system. For each telemetry window, the task is to determine whether the available traces, metrics, and logs directly support an anomaly and, if so, identify its anomaly type from the allowed categories: {allowed_anomaly_types}. The allowed anomaly types and their diagnostic criteria are:
{anomaly_type_guidance}

### Experience Pair
You will be given two previous diagnostic trajectories for the same telemetry sample: one successful and one unsuccessful.
[VerifiedLabel]
{verified_label}
[/VerifiedLabel]

[TelemetryEvidence]
{telemetry_sample}
[/TelemetryEvidence]

[SuccessfulTrajectory]
{successful_trajectory}
[/SuccessfulTrajectory]

[FailedTrajectory]
{failed_trajectory}
[/FailedTrajectory]

### Existing Insights
[CurrentInsights]
{current_skill_bank}
[/CurrentInsights]

### Insight Update Instructions
By examining and contrasting the successful and failed trajectories, together with the existing insights, update the insight set with general and high-level critiques of the failed reasoning or improved ways of reasoning that can help avoid similar failures on different telemetry samples. Emphasize how to reason better from the available telemetry evidence.

Use only ADD, AGREE, EDIT, and REMOVE:
* AGREE if an existing insight is strongly supported by this experience.
* REMOVE if an existing insight is contradicted or is similar to or duplicated by another existing insight.
* EDIT if an existing insight is not general enough or can be improved; return the complete revised insight.
* ADD if a new insight is substantially different from the existing insights and is relevant to future diagnostic tasks.

### Requirements
* Use the verified label only as post-trial feedback for identifying why the failed trajectory was unsuccessful. When forming insights, adopt the perspective of an investigator who does not know the verified outcome in advance.
* Each insight must be general, high-level, concise, easy to follow, and reusable on unseen telemetry samples.
* Do not mention the supplied trajectories or include sample-specific entities, timestamps, telemetry identifiers, or observed values in an insight.
* Return at most 4 operations, and target each existing insight at most once.
* If none of ADD, AGREE, EDIT, or REMOVE is warranted, output exactly NO_CHANGE and nothing else.

### Output Format
Use exactly one of the following formats for each operation. Output one operation per line. Do not include bullets, numbering, headings, explanations, Markdown fences, or any other text in the response.

AGREE <EXISTING INSIGHT ID>: <EXISTING INSIGHT>
REMOVE <EXISTING INSIGHT ID>: <REASON>
EDIT <EXISTING INSIGHT ID>: <COMPLETE REVISED INSIGHT>
ADD: <NEW INSIGHT>
NO_CHANGE"""


CROSS_SUCCESS_INSIGHT_PROMPT = """You are an advanced AIOps reasoning agent that can add, edit, remove, or agree with insights in an existing insight set by examining past successful diagnostic trajectories.

### Trajectory Task
The trajectories below were produced for an AIOps anomaly-diagnosis task on a {situation} system. For each telemetry window, the task is to determine whether the available traces, metrics, and logs directly support an anomaly and, if so, identify its anomaly type from the allowed categories: {allowed_anomaly_types}. The allowed anomaly types and their diagnostic criteria are:
{anomaly_type_guidance}

### Successful Experiences
You will be given successful diagnostic trajectories from different telemetry samples.
[SuccessfulExperiences]
{successful_experiences}
[/SuccessfulExperiences]

### Existing Insights
[CurrentInsights]
{current_skill_bank}
[/CurrentInsights]

### Insight Update Instructions
By examining the successful trajectories and the existing insights, update the insight set with general and high-level insights or useful ways of reasoning that can improve diagnosis on different telemetry samples. Emphasize recurring reasoning patterns that help an investigator reason better from telemetry evidence.

Use only ADD, AGREE, EDIT, and REMOVE:
* AGREE if an existing insight is strongly supported by these experiences.
* REMOVE if an existing insight is contradicted or is similar to or duplicated by another existing insight.
* EDIT if an existing insight is not general enough or can be improved; return the complete revised insight.
* ADD if a new insight is substantially different from the existing insights and is relevant to future diagnostic tasks.

### Requirements
* Use verified labels only as post-trial feedback confirming the trajectory outcomes. When forming insights, adopt the perspective of an investigator who does not know the verified outcomes in advance.
* Derive insights from reasoning patterns shared across different successful experiences, rather than from an incidental detail of one sample.
* Each insight must be general, high-level, concise, easy to follow, and reusable on unseen telemetry samples.
* Do not mention the supplied trajectories or include sample-specific entities, timestamps, telemetry identifiers, or observed values in an insight.
* Return at most 4 operations, and target each existing insight at most once.
* If none of ADD, AGREE, EDIT, or REMOVE is warranted, output exactly NO_CHANGE and nothing else.

### Output Format
Use exactly one of the following formats for each operation. Output one operation per line. Do not include bullets, numbering, headings, explanations, Markdown fences, or any other text in the response.

AGREE <EXISTING INSIGHT ID>: <EXISTING INSIGHT>
REMOVE <EXISTING INSIGHT ID>: <REASON>
EDIT <EXISTING INSIGHT ID>: <COMPLETE REVISED INSIGHT>
ADD: <NEW INSIGHT>
NO_CHANGE"""


EXPEL_INSIGHT_RETRIEVAL_PROMPT = """You are an AIOps insight retriever. Given the current telemetry evidence and a bank of insights learned from previous anomaly-diagnosis experiences, select exactly {retrieval_top_k} insights that are most relevant to reasoning about the current sample.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Retrieval Instructions
1. Select insights based on their relevance and expected usefulness for interpreting the current telemetry. Consider whether their conditions, telemetry patterns, entity scope, or diagnostic distinctions are potentially applicable to the current evidence.
2. Do not favor insights merely because they support one interpretation. Insights that help distinguish plausible competing explanations are also relevant.
3. Avoid substantially redundant selections. Prefer complementary insights that contribute distinct decision-relevant guidance.
4. Treat insights as reasoning guidance rather than evidence. Do not infer missing telemetry or make the final anomaly-detection or anomaly-type decision.

Ignore the order of the candidate insights and return insight IDs only.

### Candidate Insight Bank
{candidate_insights}

### Input Evidence
{input_evidence}

### Output Format
Output exactly {retrieval_top_k} unique IDs from the Candidate Insight Bank inside one tag and no other text:

<selected_insights>{selected_insight_id_example}</selected_insights>
"""


EXPEL_INSIGHT_TEST_PROMPT = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Retrieved Insights from Previous Experiences
The following insights are potentially relevant reasoning guidance learned from previous experiences. They are not evidence for the current sample.

Apply only insights that are supported by the current telemetry. If an insight conflicts with the current telemetry or anomaly-type guidance, follow the current telemetry and anomaly-type guidance. Do not treat repeated insights as additional evidence or use insights to introduce unsupported information.

{insights}

### Step-by-Step Analysis Instructions
Reason step by step over the supplied evidence before determining the final conclusion. Develop the reasoning process adaptively based on the current sample, without following a predefined analytical structure or fixed number of steps.

### Output Format
Use the exact structure below for your formatted report. Do not include any other text outside of these sections. Do not recommend any remediation.

**1. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**2. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


# --------------------------skill-induction-library-retrieval (3D-skill/x-skill/expel)-------------------------------


RETRIEVAL_QUERY_INSTRUCTION = (
    "Given an observed AIOps telemetry pattern and an unresolved diagnostic judgment, retrieve reusable diagnostic skills whose applicable situation, evidence pattern, interpretation, and limits can help resolve that judgment."
)

_SKILL_OBJECT_SCHEMA = """{
      "id": "",

      "name":
        "<concise name of one reusable diagnostic skill with one coherent diagnostic objective>",

      "trigger":
        "<observable reasoning situation or telemetry configuration in which this skill becomes useful>",

      "procedure": [
        "<ordered reusable reasoning step contributing to the same coherent diagnostic objective>"
      ],

      "preconditions": [
        "<reasoning-state, context, or data-availability condition that should already hold before this procedure can be meaningfully applied>"
      ],

      "skip_conditions": [
        "<observable condition indicating that this procedure is not applicable or is likely to produce a misleading conclusion>"
      ],

      "required_evidence": [
        {
          "modality": "metric | log | trace | multimodal",
          "pattern":
            "<generalized telemetry pattern that should be examined while applying this procedure>",
          "interpretation":
            "<how the observed pattern should influence the diagnostic reasoning, including important limitations when relevant>"
        }
      ],

      "failure_lessons": [
        {
          "error_pattern":
            "<generalized failure mode in applying, omitting, or misusing this specific diagnostic procedure>",
          "correction":
            "<reusable correction principle for applying this procedure more reliably>"
        }
      ],

      "meta": {
        "source_types": [],
        "support_count": 0,
        "source_ids": [],
        "merge_provenance": []
      }
    }"""


SKILL_SCHEMA = """
{
  "skills": [
""" + _SKILL_OBJECT_SCHEMA + """
  ]
}

The `skills` array may contain zero or more skill objects. Do not add, remove, or rename any skill fields."""


BOOTSTRAP_SKILL_INDUCTION_PROMPT = """You are an expert in AIOps, telemetry analysis, anomaly detection, and reusable skill induction.

Your task is to induce a minimal set of **reusable structured diagnostic skills** from multiple independent reasoning rollouts of the same telemetry sample.

You will be given:

1. The telemetry evidence for one sample, including metrics, logs, traces, and system priors.
2. The verified label of the sample.
3. Multiple independent analyses of the same sample. Some may be correct, partially correct, or incorrect.

Your goal is **not to summarize the sample or reproduce complete rollout trajectories**. Instead, compare the rollouts against the telemetry evidence and verified label, and induce only reusable diagnostic skills that capture transferable reasoning procedures, evidence-interpretation rules, and procedure-specific corrections.

### Data
[AnomalyTypeGuidance]
{anomaly_type_guidance}
[/AnomalyTypeGuidance]

[TelemetrySample]
{telemetry_sample}
[/TelemetrySample]

[VerifiedLabel]
{verified_label}
[/VerifiedLabel]

[IndependentRollouts]
{analysis_list}
[/IndependentRollouts]

### Skill Induction
#### 1. Rollout Assessment
Evaluate reasoning at the level of individual reasoning choices rather than trusting rollout-level correctness.

- A rollout with the correct final answer may still contain unsupported or incorrect reasoning.
- A rollout with an incorrect final answer may still contain locally valid reasoning.
- The verified label is authoritative for judging the final outcome, but is not itself diagnostic evidence.
- Do not treat majority agreement among rollouts as evidence of correctness.

Use the telemetry evidence to determine which reasoning choices are actually supported.

#### 2. Skill Formation
Induce each skill around one coherent, reusable local diagnostic objective.

A skill may contain multiple ordered reasoning steps when they are tightly coupled and jointly accomplish the same objective. Do not split a coherent procedure into trivial fragments, and do not combine independent objectives into an end-to-end diagnostic workflow.

Multiple rollouts may support the same skill, and one rollout may support multiple distinct skills. When several rollouts express the same underlying diagnostic procedure, consolidate their supported content into one skill candidate.

Preconditions describe what should already hold before the procedure is applied; required evidence describes what telemetry should be examined while applying it. Skip conditions must concern when this specific procedure is not applicable or is likely to produce misleading reasoning.

#### 3. Failure-Aware Induction
Use incorrect or partially incorrect reasoning to identify reusable failure lessons only when the failure is directly related to the induced procedure.

A failure lesson should capture how the procedure was omitted, misapplied, or incorrectly interpreted, and how the same procedure should be applied more reliably.

Do not attach unrelated mistakes from the same rollout to the skill. If a mistake corresponds to a different reusable diagnostic objective, induce it as a separate skill.

If no procedure-specific failure is demonstrated, leave `failure_lessons` empty.

### Induction Principles
**1. Learn contrastively.**
When rollouts differ, use their differences to identify reasoning choices that lead to better or worse diagnostic conclusions. Retain a contrast only when it is supported by the telemetry evidence. When all rollouts are incorrect, infer a corrected principle only when the missing or misinterpreted reasoning can be established from the telemetry and anomaly-type guidance.

**2. Abstract for transfer.**
Remove sample-specific entity names, timestamps, exact telemetry identifiers, literal log messages, and observed numeric values. Preserve reusable concepts such as entity scope, local baseline, temporal alignment, abrupt change, persistence, propagated effects, and cross-modal corroboration.

**3. Separate observation from interpretation.**
A telemetry pattern is not automatically evidence of an anomaly or a specific anomaly type. Preserve the distinction between what is observed and what the observation can legitimately support.

Pay particular attention to:
- temporal alignment with the relevant event or window;
- deviation from an appropriate local baseline rather than absolute magnitude alone;
- the distinction among direct diagnostic evidence, supporting evidence, contextual signals, propagated symptoms, and potentially misleading signals;
- consistency or conflict across telemetry modalities.

**4. Do not over-infer.**
Do not invent decision thresholds, fixed temporal windows or alignment tolerances, causal links, or general anomaly-pattern rules that are not supported by the telemetry or anomaly-type guidance.

Do not assume evidence that is absent from the input, and do not create unsupported preconditions, skip conditions, or failure lessons. Do not generalize a sample-specific coincidence into a reusable rule.

If the sample supports no genuinely transferable skill, return an empty skills list.

### Output Format
For this bootstrap output, set every skill's id to an empty string and meta to exactly the default values in SKILL_SCHEMA. These fields are populated by the downstream pipeline.

Return only valid JSON matching the structure below, without surrounding prose or Markdown code fences.""" + SKILL_SCHEMA



CONSOLIDATION_PROMPT = """You maintain a library of reusable AIOps diagnostic reasoning skills. Compare the supplied candidates from one sample with the existing skills and return management decisions.

### Data
[CandidateSkills]
{candidate_skills}
[/CandidateSkills]

[ExistingSkills]
{existing_skills}
[/ExistingSkills]

Each candidate has a candidate_ref and a skill object. ExistingSkills contains stored skills with IDs. Use only the supplied references and IDs.

### Compare and Group
Match skills by diagnostic objective and procedure, with compatible trigger, preconditions, skip_conditions, and required_evidence interpretations. Sharing an anomaly type, telemetry modality, or evidence-checking step alone does not establish the same objective. Attach failure_lessons only to the procedure they correct.

Prefer an existing skill that fully covers the content. Otherwise choose a compatible target that can incorporate it without losing applicability boundaries. Content grouped under one target must also be mutually compatible. Keep conflicting interpretations separate.

### Choose an Action
- aggregate: The target already covers all reusable content of every candidate in the group, including applicability boundaries, evidence interpretations, and failure lessons. No content change is needed.
- update: At least one candidate contributes compatible new knowledge. Include already-covered candidates assigned to the target in this same decision.
- add: One candidate has no suitable target or cannot be integrated without losing necessary boundaries or limitations. Preserve it as a separate skill.

Every input candidate_ref must appear exactly once across all candidate_refs lists. An add decision contains exactly one reference. Each non-null target_skill_id appears in only one decision, which includes all candidates assigned to that target. Omit existing skills that receive no candidates.

### Update Requirements
Preserve the target's useful procedure, evidence interpretations, applicability boundaries, and failure lessons. Integrate compatible new content in a logical step order without repetition.

Keep conditions attached to the steps and interpretations they qualify. Preserve uncertainty about causal conclusions.

Use only knowledge stated in the target and referenced candidates.

### Output Format
Return only a JSON object with the top-level field decisions and the five decision fields shown below.

Example structure for one add decision:
{
  "decisions": [
    {
      "candidate_refs": ["<one input candidate_ref>"],
      "action": "add",
      "target_skill_id": null,
      "reason": "<brief explanation identifying the decisive overlap, addition, or incompatibility>",
      "result_skill": null
    }
  ]
}

- add: target_skill_id and result_skill are null.
- aggregate: target_skill_id is an existing ID. result_skill is null.
- update: target_skill_id is an existing ID. result_skill is one complete skill object, not a skills list or a partial patch.

Inside result_skill, return id="" and exactly the default meta below. Keep all fields and value types. procedure must be non-empty. Other lists may be empty where no items apply. Each required_evidence modality must be one of "metric", "log", "trace", or "multimodal".

[SkillObjectStructure]
""" + _SKILL_OBJECT_SCHEMA + """
[/SkillObjectStructure]
"""

DYNAMIC_SKILL_RETRIEVAL_PROMPT = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics, and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

### Think-Search-Refine Instructions
Your first response must start with <reason>, contain non-empty analysis of the available telemetry, and close with </reason> before any action. Do not use <think>...</think>.

**1. Retrieval Decision:**
Retrieve skills if the decision still depends on interpreting an observed telemetry pattern or distinguishing plausible anomaly types, even when you have a tentative answer. If the available evidence already supports a clear answer without this help, choose the answer action. You may request retrieval in at most {max_search_turns} rounds. After </reason>, output exactly one next action: <search>...</search> or <answer>...</answer>.

**2. Retrieval Query:**
Describe the diagnostic situation and the reasoning help needed.

- Observed must state the relevant telemetry pattern, preserving diagnostic signal names and relationships supported by the current input.
- Need must state the specific interpretation or diagnostic distinction that remains unresolved.

Do not present suspected causes as observations. Omit sample IDs and incidental entity names. A modality, anomaly label, or generic request such as "analyze the anomaly" or "find relevant skills" is insufficient.

Use exactly this format:
<search>Observed: ... Need: ...</search>

**3. Retrieval Refinement:**
After each <search>...</search>, the retrieval system returns up to {retrieval_top_k} skills inside <skills>...</skills>. Retrieved skills are reusable diagnostic knowledge, not additional evidence about the current sample. The next response must contain exactly one non-empty <refine>...</refine> block, followed immediately by exactly one next action: either <search>...</search> or <answer>...</answer>.

Inside <refine>...</refine>:
- Use a returned skill only if its trigger matches the current situation, its preconditions are supported, and its skip conditions do not apply.
- Use the procedure and required_evidence to examine the current telemetry and reassess both the anomaly decision and anomaly type. Verify the evidence patterns before using their interpretations.
- Use relevant failure_lessons to check for reasoning errors and apply their corrections where supported by the evidence.
- Explain the resulting judgment and any remaining uncertainty rather than merely summarizing the skills. Retain or revise the judgment as warranted by the telemetry and anomaly-type guidance.

### Final Answer Format
Inside <answer>...</answer>, include exactly the two sections below and no other content.

**1. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**2. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""


RATIONALE_DYNAMIC_SKILL_JUDGEMENT_PROMPT = """You are generating a high-quality supervised target for an AIOps anomaly-detection and type-identification sample in a {situation} system. You will be provided with a time window and supporting evidence from traces, metrics, and logs.

A human expert has already verified the target decision for the current window:
{label_block}

According to the system design, the allowed anomaly categories and their telemetry signatures are defined by the following known guidance:

### Anomaly Type Guidance
{anomaly_type_guidance}

Your task is to perform a Think-Search-Refine process to reconstruct an evidence-grounded analytical trajectory whose final decision matches the verified target. The verified target is a supervision constraint, not telemetry evidence. The trajectory must show how the target decision can be inferred from the telemetry and applicable retrieved skills, while reading as if the target were unknown. Do not mention or cite the verified target as evidence.

### Think-Search-Refine Instructions
**1. Blind Reasoning:**
Your first response must start with <reason>, contain non-empty analysis of the available telemetry, and close with </reason> before any action. Do not use <think>...</think>. During this reasoning, treat the verified target fields as unavailable and infer the anomaly interpretation only from the telemetry evidence and anomaly-type guidance. Then, based on the current evidence, decide whether skill retrieval is necessary before making the final prediction.

**2. Retrieval Decision:**
Retrieve skills if the decision still depends on interpreting an observed telemetry pattern or distinguishing plausible anomaly types, even when you have a tentative answer. If the available evidence already supports a clear answer without this help, choose the answer action. You may request retrieval in at most {max_search_turns} rounds. After </reason>, output exactly one next action: <search>...</search> or <answer>...</answer>.

**3. Retrieval Query:**
Describe the diagnostic situation and the reasoning help needed.

- Observed must state the relevant telemetry pattern, preserving diagnostic signal names and relationships supported by the current input.
- Need must state the specific interpretation or diagnostic distinction that remains unresolved.

Do not present suspected causes as observations. Omit sample IDs and incidental entity names. A modality, anomaly label, or generic request such as "analyze the anomaly" or "find relevant skills" is insufficient.

Use exactly this format:
<search>Observed: ... Need: ...</search>

**4. Retrieval Refinement:**
After each <search>...</search>, the retrieval system returns up to {retrieval_top_k} skills inside <skills>...</skills>. Retrieved skills are reusable diagnostic knowledge, not additional evidence about the current sample. The next response must contain exactly one non-empty <refine>...</refine> block, followed immediately by exactly one next action: either <search>...</search> or <answer>...</answer>.

Inside <refine>...</refine>:
- Use a returned skill only if its trigger matches the current situation, its preconditions are supported, and its skip conditions do not apply.
- Use the procedure and required_evidence to examine the current telemetry and reassess both the anomaly decision and anomaly type. Verify the evidence patterns before using their interpretations.
- Use relevant failure_lessons to check for reasoning errors and apply their corrections where supported by the evidence.
- Explain the resulting judgment and any remaining uncertainty rather than merely summarizing the skills. Retain or revise the judgment as warranted by the telemetry and anomaly-type guidance.

### Final Answer Format
Inside <answer>...</answer>, include exactly the two sections below and no other content.

**1. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>: <class>A. The window contains a supported anomaly.</class> or <class>B. The window does not contain a supported anomaly.</class>]

**2. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If no supported anomaly is identified, write <type>None</type>.]

### Input Evidence
{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""

DYNAMIC_SKILL_JUDGEMENT_PROMPT = """You maintain a library of reusable AIOps diagnostic reasoning skills. Assess one completed rollout and return evidence-grounded management decisions.

### Data
[AnomalyTypeGuidance]
{anomaly_type_guidance}
[/AnomalyTypeGuidance]

[TelemetrySample]
{telemetry_sample}
[/TelemetrySample]

[VerifiedLabel]
{verified_label}
[/VerifiedLabel]

[Rollout R1 | anomaly_detection={anomaly_detection_outcome} | anomaly_type_identification={anomaly_type_identification_outcome}]
{completed_rollout}
[/Rollout R1]

[ExistingSkills]
{existing_skills}
[/ExistingSkills]

### Rollout Assessment
**1. Check the reasoning.**
Read the initial <reason> and any later <refine> blocks. Check whether the cited telemetry exists and whether it supports the anomaly decision and anomaly type under AnomalyTypeGuidance. A correct answer can contain a mistaken step, and a wrong answer can contain useful steps.

**2. Check how retrieved skills were used.**
If retrieval occurred, use the returned skill IDs and the later reasoning to identify which skill instructions were followed.
- Check whether the skill's preconditions held, whether a skip condition applied, and whether the rollout followed its procedure and evidence requirements.
- If the skill already stated the necessary condition but the rollout ignored it, identify the application error. If the skill itself omitted or misstated a condition, identify the correction supported by the telemetry.

**3. Identify reusable lessons.**
Retain diagnostic steps that the evidence supports and that could help with another sample. Add an entry to failure_lessons only when the rollout and telemetry establish a specific application error or a defect in the skill's procedure, and support a reusable correction.

Describe each lesson around one diagnostic task. Replace sample-specific names, timestamps, telemetry IDs, literal messages, and measured values with reusable descriptions. Keep the diagnostic signals and relevant relationships.

### Compare and Group
Compare the supported findings with all skills in ExistingSkills, including those not retrieved in this rollout.

Match skills by diagnostic objective and procedure, with compatible trigger, preconditions, skip_conditions, and required_evidence interpretations. Sharing an anomaly type, telemetry modality, or evidence-checking step alone does not establish the same objective. Attach failure_lessons only to the procedure they correct.

Prefer an existing skill that fully covers the content. Otherwise choose a compatible target that can incorporate it without losing applicability boundaries. Content grouped under one target must also be mutually compatible. Keep conflicting interpretations separate.

### Choose an Action
- aggregate: The target already covers the supported reusable finding, including any specific failure correction. Different wording or a new example alone does not make it new knowledge. Merely mentioning or retrieving a skill, or ruling out an anomaly type, is not enough to aggregate with that skill. No content change is needed.
- update: At least one finding contributes a supported addition or correction to the same diagnostic procedure. Combine all compatible findings assigned to the target into one complete update.
- add: A reusable procedure has no suitable target or cannot be integrated without losing necessary boundaries or limitations. Combine equivalent findings into one new skill.

Return {"decisions": []} when no supported reusable finding is established.

### Update Requirements
Revise the relevant entries in place, merging equivalent rules and removing wording that the correction supersedes or contradicts. Preserve other useful content without duplicating it.

Keep conditions attached to the steps and interpretations they qualify. Preserve uncertainty about causal conclusions.

Ground additions and corrections in the supplied telemetry and anomaly-type guidance. Do not invent thresholds or evidence patterns to explain the label.

### Output Format
Return only a JSON object with a decisions array. Every decision must contain exactly action, target_skill_id, reason, and result_skill. The decision-level reason briefly explains why the supported finding warrants the chosen action. A non-null target_skill_id must come from ExistingSkills and appear in at most one decision.

Set target_skill_id and result_skill according to the action:
- aggregate: use an existing target_skill_id and set result_skill to null.
- update: use an existing target_skill_id and return one complete updated skill in result_skill.
- add: set target_skill_id to null and return one complete new skill in result_skill.

Example structure for one aggregate decision:
{
  "decisions": [
    {
      "action": "aggregate",
      "target_skill_id": "<existing skill ID>",
      "reason": "<brief evidence-grounded reason why the target already covers this finding>",
      "result_skill": null
    }
  ]
}

For add and update, result_skill must follow SkillObjectStructure below. Set id to "" and meta to the defaults shown. Keep procedure non-empty. Other lists may be empty. Each required_evidence modality must be one of "metric", "log", "trace", or "multimodal".

[SkillObjectStructure]
""" + _SKILL_OBJECT_SCHEMA + """
[/SkillObjectStructure]"""


#  -------------------------------old version-----------------------------------------------------
NEZHA_ANOMALY_TYPE_SPECSv1 = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly means that one service pod experiences processor pressure because it competes for CPU time or consumes unusually much CPU. Its CPU usage or usage rate should become clearly high or rise sharply from a stable baseline at or just after the window start. Slower or failed requests involving the same pod may confirm the impact. Modest or low-level CPU changes, and latency without a corresponding same-pod CPU change, are insufficient."
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly means that communication is delayed on one concrete source-to-destination path rather than inside an endpoint pod. EdgeLatency on that path should rise clearly at or just after the window start. Several aligned measurements support the diagnosis. A non-trivial rise from near zero can also be sufficient even in one direction when it coincides with service impact. Pod-level or frontend latency alone is insufficient. Tiny path changes and latency attributable to ordinary request processing, dependencies, CPU pressure, or code errors are also insufficient."
        ),
    },
    {
        "name": "CODE_ERROR",
        "definition": (
            "A code error means that application logic in one pod or service either raises an exception or returns an invalid result, state, or status. Exceptions are supported by same-application errors, failure messages, or stack traces. Abnormal returns may instead appear as validation failures, query failures, unexpected states, or fallback outputs without a stack trace. The evidence should identify the affected application near the window start. Request failures or a clear success-rate drop may corroborate direct evidence and are required when the supporting failure message is only propagated from elsewhere. Ordinary successful or dependency logs and isolated small success-rate changes are insufficient."
        ),
    },
)

NEZHA_ANOMALY_TYPE_SPECS_v2 = (
    {
        "name": "CPU",
        "definition": (
            "CPU fault on one concrete affected pod. It requires a pronounced CPU usage/rate deviation on that pod relative to its local trend at or just after the window start, with either a clearly high absolute CPU level or a large deviation from a stable local baseline."
        ),
        "strong_examples": (
            "A clearly high same-pod CPU level or large abrupt CPU jump with aligned same-pod impact evidence.",
        ),
        "weak_examples": (
            "A modest, low-absolute, or purely relative CPU increase.",
            "A medium CPU increase whose main support is only concurrent latency or service degradation.",
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "Network delay on one concrete communication path. It requires a pronounced EdgeLatency deviation on one named source_destination path at or just after the window start."
        ),
        "strong_examples": (
            "Multiple aligned latency values or quantiles on the same communication path are not isolated evidence.",
            "A one-direction EdgeLatency increase from near zero may support NETWORK when the value becomes non-trivial for that path and is temporally aligned with service latency impact.",
        ),
        "weak_examples": (
            "PodClientLatency, PodServerLatency, FrontendLatency, or propagated service-level latency alone.",
            "A tiny EdgeLatency fluctuation that remains negligible for the path and has no aligned impact evidence.",
            "Latency explainable by ordinary request, business, dependency, CPU, or code-error behavior.",
        ),
    },
    {
        "name": "CODE_ERROR",
        "definition": (
            "Application-level fault on one concrete affected pod or service. It includes exception faults and abnormal-return faults; abnormal-return faults may not have stack traces."
        ),
        "strong_examples": (
            "A same-pod error or exception log near the window start, especially with propagated frontend failure or SuccessRate drop.",
            "A clear same-pod abnormal-return pattern, failed return/status behavior, or same-service SuccessRate collapse near the window start.",
            "A propagated failure message can support CODE_ERROR only when it specifically implicates the affected service as the failing application component and aligns with affected-pod latency, SuccessRate, or request-impact evidence.",
        ),
        "weak_examples": (
            "A tiny or isolated SuccessRate fluctuation without aligned request, return, latency, or propagated failure evidence.",
            "Generic downstream failure wording that does not identify or align with the affected pod or service.",
            "Ordinary successful request or dependency logs without abnormal return, failure, or impact signal.",
        ),
    }
)

AIOPS2021_ANOMALY_TYPE_SPECSv1 = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly means that one host, service, or process cannot handle work normally because its overall processor demand becomes unusually high. Aggregate CPU usage or load on that same entity should rise clearly within the current window, often together with service slowdown. One busy core, a modest or isolated relative increase, and latency, failed requests, or service degradation without aggregate same-entity CPU pressure are insufficient."
        ),
    },
    {
        "name": "DISK",
        "definition": (
            "A disk anomaly means that storage operations on one host, service, or device become congested, or that usable disk space is close to exhaustion. Direct evidence should show a device staying busy while storage work queues or slows, rising I/O wait or latency, abnormal read or write throughput, or filesystem space or inodes running out within the current window. Generic service latency or request failure without direct disk evidence and small isolated disk changes are insufficient."
        ),
    },
    {
        "name": "JVM;CPU",
        "definition": (
            "A JVM CPU anomaly means that the Java or Tomcat runtime of one service consumes abnormally high processor time. JVM load or Java process CPU should rise clearly within the current window, possibly with abnormal thread activity and service slowdown. Host CPU pressure alone is insufficient, and heap or garbage-collection pressure belongs to JVM memory unless runtime CPU is also abnormal."
        ),
    },
    {
        "name": "JVM;MEMORY",
        "definition": (
            "A JVM memory anomaly means that one Java runtime can no longer manage its heap or memory pools normally and approaches or reaches an out-of-memory condition. Strong evidence includes heap usage that remains near exhaustion, frequent or full garbage collection that cannot restore healthy memory headroom, exhausted memory pools, or an explicit OutOfMemoryError on the same JVM. Heap growth alone and host memory pressure without JVM-specific evidence are insufficient."
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "A memory anomaly means that one host or process outside the JVM is losing usable memory and moving toward exhaustion. Within the current window, free or available memory should fall, consumption should continue to grow from its local baseline, or the system should begin swapping, paging, or invoking the out-of-memory killer. High usage alone is insufficient when it remains stable around the window, even if free memory is already low, or when available memory remains healthy. JVM heap, garbage-collection, and Java out-of-memory evidence belong to JVM memory."
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly means that packets are delayed or lost, or that a connection path between concrete services, hosts, or endpoints becomes unreliable. A repeated same-path latency rise, timeout, connection failure, or direct packet-loss behavior within the current window provides direct evidence. Isolated high-latency logs and raw cumulative counter changes or resets are insufficient unless they align with one of these signals or with service impact."
        ),
    },
)


AIOPS2021_ANOMALY_TYPE_SPECS_v2 = (
    {
        "name": "CPU",
        "definition": (
            "CPU resource pressure or excessive CPU consumption on one concrete host, service, or process entity, "
            "requiring a pronounced increase in aggregate CPU utilization, CPU load, or multi-core pressure within the current window."
        ),
        "strong_examples": (
            "Same-entity aggregate or multi-core CPU pressure with aligned service impact.",
        ),
        "weak_examples": (
            "A single CPU core reaching 100% while aggregate CPUCpuUtil and CPULoad remain low or stable.",
            "A modest, isolated, or purely relative CPU increase.",
            "Latency, failed requests, or service degradation without same-entity CPU pressure.",
        ),
    },
    {
        "name": "DISK",
        "definition": (
            "Disk I/O or disk-space pressure on one concrete host, service, or disk device, "
            "requiring direct storage evidence such as high disk utilization, I/O wait, disk latency, queueing, throughput, inode pressure, or space exhaustion within the current window."
        ),
        "weak_examples": (
            "Generic service latency or request failure without direct disk evidence.",
            "A small isolated disk metric fluctuation.",
        ),
    },
    {
        "name": "JVM;CPU",
        "definition": (
            "JVM or Java/Tomcat runtime CPU pressure on one concrete service or JVM process, "
            "requiring a pronounced increase in Java process CPU, JVM CPU load, Tomcat runtime CPU, or abnormal thread activity within the current window."
        ),
        "weak_examples": (
            "Host-level CPU pressure without JVM-specific runtime evidence.",
            "JVM memory, GC, or heap pressure without a JVM CPU root signature.",
        ),
    },
    {
        "name": "JVM;MEMORY",
        "definition": (
            "JVM heap, memory-pool, GC, or out-of-memory pressure on one concrete service or JVM process within the current window."
        ),
        "strong_examples": (
            "GC recovery failure, frequent/full GC, Java heap or memory-pool exhaustion, or OutOfMemoryError aligned with JVM memory metrics.",
        ),
        "weak_examples": (
            "HeapMemoryUsed increase alone without high heap usage, GC pressure, memory-pool exhaustion, or OOM behavior.",
            "Host-level memory pressure without JVM heap, GC, memory-pool, or OOM evidence.",
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "Host or process memory pressure outside JVM heap-specific failures, requiring same-entity memory exhaustion or clear worsening within the current window."
        ),
        "strong_examples": (
            "A sharp drop in free or available memory, rising memory usage from the local baseline, swap or paging pressure, process memory growth, or OOM/kill behavior on the same entity.",
        ),
        "weak_examples": (
            "High MEMUsedMemPerc with low MEMFreeMem is insufficient if it is stable around the window.",
            "High MEMUsedMemPerc alone when free or available memory remains healthy.",
            "JVM heap, GC, or Java OutOfMemoryError evidence should be treated as JVM;MEMORY.",
        ),
    },
)

AIOPS2022_ANOMALY_TYPE_SPECSv1 = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly means a pronounced, temporally aligned rise or spike in CPU utilization, load, run-queue pressure, or throttling on one node, pod, container, service, or process. This includes container CPU load and node CPU spiking. An abnormal drop or loss of node-level CPU activity may instead indicate node CPU failure. A container-level rise from a stable local baseline may be sufficient without node-level saturation or service slowdown. A high but stable value is insufficient unless it is clearly abnormal for the same entity or indicates saturation. A modest or trend-consistent fluctuation and latency or failures without an aligned CPU deviation are also insufficient."
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "A memory anomaly means abnormal memory growth or pressure on one node, pod, container, service, or process. Direct evidence includes a pronounced, temporally aligned rise in memory usage or working set, sustained growth without recovery, a clear fall in free or available memory, swap or paging pressure, or allocation failures. A pronounced rise may be sufficient for container memory load or node memory consumption even when exhaustion or a memory limit is not observed. A stable value is insufficient when it shows neither reduced headroom nor an abnormal same-entity change. A modest or trend-consistent fluctuation and a change only on an unrelated scope are also insufficient."
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly means that communication associated with a specific container, service, endpoint, or source-to-destination path becomes abnormally slow or unreliable because packets are delayed, lost, corrupted, or duplicated. Direct evidence includes a pronounced or repeated same-path latency rise, timeout or connection failure, packet drops or retransmissions, packet or checksum errors, duplicate-packet behavior, or an aligned traffic discontinuity. When packet-level telemetry is sparse, a pronounced, temporally aligned same-path latency or failure pattern may be sufficient if resource, application, and dependency evidence do not provide a better explanation. An isolated high-latency log or a cumulative packet-counter change, wrap, or reset is insufficient without an aligned path-level abnormality."
        ),
    },
    {
        "name": "DISK",
        "definition": (
            "A disk anomaly means abnormal storage load, congestion, or space pressure on one node, pod, container, filesystem, or device. Direct evidence includes a pronounced localized rise in read or write throughput, high device utilization, queue depth, I/O wait or read/write latency, disk usage nearing capacity, or free space or inodes running out. A pronounced container read or write I/O load may be sufficient without a simultaneous rise in node-level utilization or I/O wait. Generic request latency without an aligned storage signal, normal cumulative I/O growth, and small or trend-consistent disk changes are insufficient."
        ),
    },
    {
        "name": "POD_FAILURE",
        "definition": (
            "A pod failure means that the main application process terminates unexpectedly, causing one pod or service instance to stop, restart, or abruptly lose activity. Direct evidence includes a restart, non-zero or termination exit code, crash-loop, fatal log, or a coherent disappearance or reset across multiple process, resource, or traffic signals from the same pod. When explicit lifecycle evidence is absent, an abrupt, temporally aligned loss or reset of multiple same-pod signals may be sufficient. A transient request failure, a propagated downstream error, one missing telemetry stream, or ordinary scaling, rollout, or deliberate shutdown is insufficient without aligned evidence that the target process stopped."
        ),
    },
)

AIOPS2022_ANOMALY_TYPE_SPECS_v2 = (
    {
        "name": "CPU",
        "definition": (
            "Node, pod, container, service, or process CPU saturation or CPU failure shown by "
            "aggregate CPU utilization, CPU load, CPU throttling, or related CPU metrics."
        ),
        "examples": (
            "Kubernetes Container CPU Load",
            "Node CPU Failure or Node CPU Spiking",
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "Node, pod, container, service, or process memory pressure shown by memory exhaustion, "
            "high memory usage, memory failure, or memory usage that does not recover."
        ),
        "examples": (
            "Kubernetes Container Memory Load",
            "Node Memory Consumption",
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "Container or service network loss, latency, retransmission, connection failure, "
            "saturation, or packet-level abnormality."
        ),
        "examples": (
            "Kubernetes Container Network Latency or Packet Loss",
            "Kubernetes Container Network Resource Packet Corruption or Duplication",
        ),
    },
    {
        "name": "DISK",
        "definition": "Node or container disk space pressure, abnormal disk I/O, io-wait, or disk-related errors.",
        "examples": (
            "Kubernetes Container Read I/O Load or Write I/O Load",
            "Node Disk Read I/O, Write I/O, or Disk Space Consumption",
        ),
    },
    {
        "name": "POD_FAILURE",
        "definition": (
            "Pod or container lifecycle failure shown by process termination, crash, restart, "
            "or abrupt loss of pod activity."
        ),
        "examples": (
            "Kubernetes Container Process Termination",
        ),
    },
)


# AIOPS2025_ANOMALY_TYPE_SPECS: Sequence[Dict[str, Any]] = (
#     {
#         "name": "CPU",
#         "definition": "CPU saturation, excessive CPU load, throttling, or a CPU failure on the affected scope.",
#     },
#     {
#         "name": "MEMORY",
#         "definition": "Memory pressure, heap exhaustion, an out-of-memory condition, or abnormal memory growth outside the JVM-specific categories.",
#     },
#     {
#         "name": "NETWORK",
#         "definition": "Packet loss, latency, corruption, DNS failure, or another network-path abnormality.",
#     },
#     {
#         "name": "DISK",
#         "definition": "Disk capacity, disk I/O, io-wait, or disk-device failure.",
#     },
#     {
#         "name": "POD_FAILURE",
#         "definition": "Pod or container termination, crash, kill, restart, or abrupt lifecycle failure.",
#     },
#     {
#         "name": "PORT_MISCONFIG",
#         "definition": "A wrong, unavailable, or conflicting port configuration that prevents expected communication.",
#     },
#     {
#         "name": "CODE_ERROR",
#         "definition": "An application-code exception, erroneous code path, or non-JVM-specific software error.",
#     },
#     {
#         "name": "JVM;CPU",
#         "definition": "JVM-level excessive CPU consumption or CPU saturation.",
#     },
#     {
#         "name": "JVM;GC",
#         "definition": "Abnormal garbage-collection frequency, pause time, or GC behavior.",
#     },
#     {
#         "name": "JVM;EXCEPTION",
#         "definition": "A JVM exception or JVM application-runtime failure.",
#     },
#     {
#         "name": "JVM;LATENCY",
#         "definition": "JVM-level request, thread, or execution latency abnormality.",
#     },
# )

AIOPS2025_ANOMALY_TYPE_SPECSv1 = (
    {
        "name": "CPU",
        "definition": (
            "A CPU anomaly means that one node, pod, container, service, or process cannot handle work normally because processor demand becomes unusually high or spikes sharply. Node-level evidence should show a pronounced rise in aggregate CPU usage or load and may align with degradation across several hosted pods. Container-level evidence should show high or sharply rising CPU usage, load, or throttling on the affected workload, possibly with aligned request latency. A modest or isolated change, one busy core, and latency or failures without same-scope CPU pressure are insufficient. JVM-specific processor pressure belongs to the JVM CPU category when direct runtime attribution is available."
        ),
    },
    {
        "name": "MEMORY",
        "definition": (
            "A memory anomaly means that one node, pod, container, process, or JVM is losing usable memory and approaching or reaching exhaustion. Direct evidence includes rising node memory usage with falling available memory, a pod working set growing toward its limit, sustained process memory growth, swap or paging pressure, allocation failure, heap exhaustion, or out-of-memory behavior on the same entity. High usage alone is insufficient when it remains stable around the window, retains healthy headroom, or appears only on an unrelated scope. Abnormal garbage-collection frequency or pause time without memory exhaustion belongs to the JVM garbage-collection category."
        ),
    },
    {
        "name": "NETWORK",
        "definition": (
            "A network anomaly means that communication on one concrete source-to-destination path becomes slow or unreliable because of delay, packet loss, packet corruption, or name-resolution failure. Direct evidence includes a pronounced or repeated same-path round-trip latency rise, dropped packets or retransmissions, timeouts or connection failures, corrupted or malformed data attributable to transit, or explicit DNS lookup, response, or reachability errors. Request failures and service latency may confirm the impact but cannot establish a network anomaly without a coherent path-level or DNS signature. Endpoint slowdown explainable by CPU, memory, disk, application, or JVM behavior and raw cumulative network-counter changes without aligned failure or latency evidence are insufficient."
        ),
    },
    {
        "name": "DISK",
        "definition": (
            "A disk anomaly means that one node or containerized workload cannot use storage normally because disk space is exhausted, storage operations are congested, or filesystem I/O fails. Direct node evidence includes filesystem usage approaching capacity, shrinking free space or inodes, high device utilization, queueing, I/O wait, or read and write latency. Direct workload evidence includes repeated read, write, permission, file-descriptor, or filesystem-call errors on the affected pod, service, device, or mounted volume, possibly with abnormal I/O activity or aligned slowdown. Generic database or request errors without a storage signature, normal cumulative I/O growth, and small isolated disk changes are insufficient."
        ),
    },
    {
        "name": "POD_FAILURE",
        "definition": (
            "A pod failure means that one pod or service instance cannot continue running because its main process crashes, exits, is killed, or is evicted. Direct evidence includes an abnormal lifecycle event, process-count disappearance or reset, restart or uptime reset, termination or connection-refused logs, or an abrupt loss of same-pod requests, responses, and traffic followed by downstream unavailability. A transient request failure, propagated error, missing telemetry by itself, and ordinary scaling, rollout, or deliberate shutdown behavior without direct lifecycle or termination evidence are insufficient."
        ),
    },
    {
        "name": "PORT_MISCONFIG",
        "definition": (
            "A port misconfiguration means that one service directs traffic to a wrong, unavailable, conflicting, or incorrectly mapped target port, preventing the expected connection from being established. Direct evidence includes an explicit port or endpoint mismatch, configuration change, repeated dialing or connection-refused failures to the same target port, or consistent unavailability immediately after the mapping becomes invalid. Generic timeouts, network loss, DNS failures, and application errors that do not identify a port mismatch are insufficient."
        ),
    },
    {
        "name": "CODE_ERROR",
        "definition": (
            "A code error means that non-JVM-specific application logic in one service raises an exception, follows an erroneous path, or uses an invalid application configuration and therefore cannot complete the intended operation. Direct evidence includes a same-service stack trace, panic, explicit method or database error, invalid client endpoint or state, failed precondition, or other failure message that identifies the application component responsible. Request errors, timeouts, and downstream unavailability may confirm the impact but cannot establish a code error without direct application evidence. An explicit target-port mismatch belongs to PORT_MISCONFIG, while a Java-runtime exception with JVM-specific evidence belongs to the JVM exception category."
        ),
    },
    {
        "name": "JVM;CPU",
        "definition": (
            "A JVM CPU anomaly means that one Java runtime consumes abnormally high processor time or creates excessive runtime CPU pressure. Direct evidence includes a JVM-specific CPU stress signal, abnormal Java process or runtime CPU activity, or unusual thread execution aligned with a pronounced CPU rise on the same pod and possible request slowdown. Pod or node CPU pressure without JVM-specific attribution, and JVM exception, garbage-collection, or latency evidence without abnormal runtime CPU, are insufficient."
        ),
    },
    {
        "name": "JVM;GC",
        "definition": (
            "A JVM garbage-collection anomaly means that one Java runtime performs collection too frequently or pauses application work for unusually long periods. Direct evidence includes JVM-specific collection or pause signals, repeated or prolonged GC activity, full-collection behavior, or failure to regain healthy heap headroom after collection on the same runtime. Generic request latency, heap growth alone, and shared JVM wrapper or instrumentation messages without direct abnormal GC evidence are insufficient."
        ),
    },
    {
        "name": "JVM;EXCEPTION",
        "definition": (
            "A JVM exception anomaly means that application execution in one Java runtime aborts or fails because an exception is thrown. Direct evidence includes a same-runtime exception marker, thrown-exception message, stack trace, runtime error, or explicit failure identifying the affected Java method or service. Generic invocation wrappers, transformation or instrumentation messages, request errors, and CPU or network changes without an underlying JVM exception are insufficient."
        ),
    },
    {
        "name": "JVM;LATENCY",
        "definition": (
            "A JVM latency anomaly means that one Java method, request handler, thread, or runtime execution path becomes abnormally slow. Direct evidence includes a JVM-specific method or execution-latency signal aligned with a pronounced rise in response or round-trip time for the same service and window. Service latency alone is insufficient when it is better explained by network delay, CPU pressure, garbage collection, an exception, or a downstream dependency, and generic JVM wrapper messages do not establish runtime latency."
        ),
    },
)


AIOPS2025_ANOMALY_TYPE_SPECS_v2 = (
    {
        "name": "CPU",
        "definition": "CPU saturation, excessive CPU load, throttling, or a CPU failure on the affected scope.",
    },
    {
        "name": "MEMORY",
        "definition": (
            "Host-, node-, pod-, container-, or non-JVM process-level memory pressure, exhaustion, or abnormal memory growth. JVM heap exhaustion and JVM out-of-memory conditions belong to JVM."
        ),
    },
    {
        "name": "NETWORK",
        "definition": "Packet loss, latency, corruption, DNS failure, or another network-path abnormality.",
    },
    {
        "name": "DISK",
        "definition": "Disk capacity, disk I/O, io-wait, or disk-device failure.",
    },
    {
        "name": "POD_FAILURE",
        "definition": "Pod or container termination, crash, kill, restart, or abrupt lifecycle failure.",
    },
    {
        "name": "PORT_MISCONFIG",
        "definition": "A wrong, unavailable, or conflicting port configuration that prevents expected communication.",
    },
    {
        "name": "CODE_ERROR",
        "definition": "An application-code exception, erroneous code path, or non-JVM-specific software error.",
    },
    {
        "name": "JVM",
        "definition": (
            "Abnormal Java runtime behavior, including excessive JVM CPU consumption, abnormal garbage collection, JVM heap or memory exhaustion, JVM out-of-memory conditions, JVM exceptions, or JVM-level execution latency."
        ),
    },
)


# =============================================================================
# Meta-CoT library prompts (docs/library.md)
#
# The four templates below share one skeleton: task + K1 guidance + [digest] +
# library + evidence. The five ablation groups of L0.4 are produced by switching two
# controlled blocks only: `digest_block` (empty | digest) and `library_block`
# (empty | a single entry | the whole library). Everything else is byte-identical,
# which is what makes group D vs E a clean measurement.
#
# Prompt shape follows the existing optimised template so the evaluation script and
# the output parser stay unchanged: three numbered sections after the think block.
# =============================================================================

LIB_TASK_HEADER = """You are an AIOps anomaly judge for a {situation} system. The input contains a time window and candidate evidence from traces, metrics and logs. Your job is to determine whether the current window contains a directly supported anomaly and, if so, identify its anomaly type from the allowed categories {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}
"""

LIB_SELECT_RULES = """### Strategy Selection
You may be given a numbered list of candidate analysis strategies. Each strategy is a typed reasoning path: every step is tagged with the evidence modality it must read, where L = logs, T = traces, M = metrics.

Procedure:
1. If a candidate list is present, write the `[Select]` line naming exactly one strategy id and one fallback id. If no candidate list is present, skip this line.
2. If you selected a strategy, instantiate every step in order, citing the evidence IDs that each step reads. Otherwise reason directly over the evidence.
3. Conclude with sections 1, 2, and 3.

Format before section 1, on separate lines:
[Select] primary <id> (why: <one clause>); fallback <id>
[<id>.<step number>] <what that step finds, citing evidence IDs>
"""

LIB_OUTPUT_FORMAT = """
### Output Format
Use the exact structure below. Do not include any other text outside these sections. Do not recommend any remediation.

**1. Explanation:**
[One concise, evidence-grounded paragraph explaining the decision. Mention only the span/metric/log IDs and entity names that directly support it.]

**2. Anomaly Detection:**
[Write exactly one listed option wrapped in <class>...</class>:
- <class>A. The window contains a supported anomaly.</class> (ONLY when a specific anomaly type from {allowed_anomaly_types} is supported)
- <class>B. The window does not contain a supported anomaly.</class> (REQUIRED when no supported anomaly is found and type is None)]

**3. Anomaly Type Identification:**
[Write exactly one anomaly type from {allowed_anomaly_types} wrapped in <type>...</type>. If you chose class B (no supported anomaly), write <type>None</type>. Never pair class A with <type>None</type>.]
"""

LIB_EVIDENCE_BLOCK = """
### Input Evidence
The current window and its surrounding evidence are provided below:

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}"""

# Group A/B: one strategy (R0), with or without the digest.
# Group C/D: the whole library, with or without the digest.
# Group E: no strategy at all, digest only.
# The `{digest_block}` and `{library_block}` slots are the only controlled variables.
# The evidence block is inserted by `library/prompts.py` according to `block_order`
# (`cover` vs `eval`); do not append LIB_EVIDENCE_BLOCK here or its unfilled
# `{window_block}`/`{trace_text}` placeholders leak into every rendered prompt.
LIB_INPUT = (
    LIB_TASK_HEADER
    + "\n{digest_block}\n"
    + "{library_block}\n"
    + "{select_rules_block}\n"
    + "{forced_block}\n"
    + LIB_OUTPUT_FORMAT
)

# Five-group ablation uses ONE template for every group. The library slot is always
# present; when a group gets no strategies it receives LIB_EMPTY_LIBRARY, which is
# itself part of the controlled block. Keeping the instruction tail identical is what
# makes "remove the library block" a valid way to isolate the library's contribution.
LIB_EMPTY_LIBRARY = """### Candidate Analysis Strategies
(none: no candidate strategy is provided for this window)"""
LIB_INPUT_NO_LIBRARY = LIB_INPUT  # retained name, now identical to LIB_INPUT

# Forced-selection directive: placed inside `{forced_block}` (right after strategy
# selection rules, before output format and evidence) rather than dangling after 6k
# tokens of evidence, which caused closed-think Qwen3.5 to emit `<class>A` + `<type>None`.
LIB_FORCED_PREFILL = (
    "Forced strategy assignment: [Select] primary {strategy_id} (forced by the router); fallback {fallback_id}\n"
    "You must use strategy {strategy_id}, instantiate its steps in order with evidence IDs, and then output sections 1, 2, and 3.\n"
)

# Rationalization (S4) template: same prompt shape, plus the target the model must write.
LIB_RATIONALE = (
    LIB_TASK_HEADER
    + "\n{digest_block}\n"
    + "{library_block}\n"
    + "{select_rules_block}\n"
    + "{forced_block}\n"
    + """
### Reference label (ground truth for this window)
{label_block}
"""
    + LIB_OUTPUT_FORMAT
)

# Rule audit rendering (L0.6 step 2). Read-only text, never sent to the executor.
RULE_AUDIT = """### Rule audit input
rule_id: {rule_id}
kind: {kind}
expression: {expression}
trigger_count: {trigger_count}
trigger_rate: {trigger_rate}
label_distribution: {label_distribution}
normal_precision: {normal_precision}
success_rate_on_triggered: {success_rate_on_triggered}
library_mean_success_rate: {library_mean_success_rate}
"""
