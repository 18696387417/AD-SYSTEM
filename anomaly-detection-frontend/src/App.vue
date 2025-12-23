<template>
  <el-container class="app-container">
    <div class="app-background app-background--one"></div>
    <div class="app-background app-background--two"></div>

    <el-header class="app-header">
      <NavBar :status="navStatus" @open-config="openConfig" @open-history="openHistory" />
    </el-header>

    <el-main class="main-content">
      <section class="workspace">
        <header class="workspace__intro">
          <h1>AI 图像异常检测</h1>
          <p>上传工业图像，快速定位异常并输出标准化检测报告。</p>
        </header>

        <ImageView
          :inputImage="inputImage"
          :outputImage="outputImage"
          :showMask="showMask"
          :loading="loading"
          :boxes="boxes"
          @clear="handleClear"
        />

        <ControlPanel
          :loading="loading"
          :currentModelName="currentModelName"
          @upload="handleUpload"
          @detect="handleDetect"
          @export-pdf="handleExportPDF"
          @clear="handleClear"
        />

        <el-card v-if="scores && !loading" class="score-card" shadow="hover">
          <template #header>
            <div class="score-card__header">
              <span>检测评分</span>
              <small>数值越大表示异常可能性越高</small>
            </div>
          </template>
          <el-alert
            v-if="verdict !== null"
            class="score-alert"
            :type="verdict ? 'error' : 'success'"
            :closable="false"
            :title="verdict ? `综合分数 ${formatScore(combinedScore)} >= 阈值 ${formatScore(thresholdValue)}` : `综合分数 ${formatScore(combinedScore)} < 阈值 ${formatScore(thresholdValue)}`"
            :description="verdict ? '判定为异常' : '判定为正常'"
            show-icon
          />
          <el-descriptions :column="2" border size="small">
            <el-descriptions-item label="PatchCore">
              {{ formatScore(scores.image_patchcore) }}
            </el-descriptions-item>
            <el-descriptions-item label="邻域分布">
              {{ formatScore(scores.image_nb) }}
            </el-descriptions-item>
            <el-descriptions-item label="位置分布">
              {{ formatScore(scores.image_coor) }}
            </el-descriptions-item>
            <el-descriptions-item label="融合评分">
              {{ formatScore(scores.image_combined) }}
            </el-descriptions-item>
          </el-descriptions>
        </el-card>
      </section>
    </el-main>

    <ServerConfig v-model="showConfig" :models="models" @save="saveServerConfig" @fetch-models="fetchModels" />

    <el-dialog v-model="showHistory" width="780px" class="history-dialog" @close="closeHistory">
      <template #header>
        <div class="history-dialog__header">
          <div class="history-dialog__title">
            <span>检测历史</span>
            <el-radio-group v-model="historyFilter" size="small">
              <el-radio-button label="all">全部</el-radio-button>
              <el-radio-button label="normal">正常</el-radio-button>
              <el-radio-button label="abnormal">异常</el-radio-button>
            </el-radio-group>
          </div>
          <div class="history-dialog__actions">
            <el-select
              v-model="historyExportType"
              placeholder="选择导出范围"
              size="small"
              class="history-dialog__select"
              :teleported="false"
            >
              <el-option
                v-for="option in historyExportOptions"
                :key="option.value"
                :label="option.label"
                :value="option.value"
              />
            </el-select>
            <el-button
              type="primary"
              size="small"
              :disabled="!exportableRecords.length"
              @click="exportHistoryPDF"
            >
              导出PDF
            </el-button>
          </div>
        </div>
      </template>
      <template v-if="filteredHistoryRecords.length">
        <el-table :data="filteredHistoryRecords" max-height="360" stripe>
          <el-table-column label="序号" width="70" align="center" type="index" />
          <el-table-column prop="filename" label="图片名" min-width="140" show-overflow-tooltip />
          <el-table-column label="判定" width="100" align="center">
            <template #default="scope">
              <el-tag :type="scope.row.tagType" effect="dark">
                {{ scope.row.statusText }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column label="综合评分" width="120" align="center">
            <template #default="scope">
              {{ formatScore(scope.row.combinedScore) }}
            </template>
          </el-table-column>
          <el-table-column prop="timestampText" label="检测时间" min-width="160" />
          <el-table-column label="详情" width="110" align="center">
            <template #default="scope">
              <el-button type="primary" link @click="viewHistoryDetail(scope.row)">
                查看
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </template>
      <el-empty
        v-else
        :description="historyRecords.length ? '当前筛选无记录' : '暂无检测记录'"
      />
    </el-dialog>

    <el-dialog
      v-model="showHistoryDetail"
      title="检测详情"
      width="720px"
      class="history-detail-dialog"
      @close="closeHistoryDetail"
    >
      <template v-if="selectedHistory">
        <div class="history-detail__meta">
          <div>
            <div class="history-detail__title">{{ selectedHistory.filename }}</div>
            <div class="history-detail__subtitle">
              {{ selectedHistory.timestampText }} · {{ selectedHistory.modelName }}
            </div>
          </div>
          <el-tag :type="selectedHistory.tagType" size="large">
            {{ selectedHistory.statusText }}
          </el-tag>
        </div>

        <div class="history-detail__images">
          <div class="history-detail__image-block">
            <span class="history-detail__image-label">原图</span>
            <div class="history-detail__image-holder">
              <img v-if="selectedHistory.originalImage" :src="selectedHistory.originalImage" alt="原图" />
              <div v-else class="history-detail__placeholder">无原图</div>
            </div>
          </div>
          <div class="history-detail__image-block">
            <span class="history-detail__image-label">热力图</span>
            <div class="history-detail__image-holder">
              <img v-if="selectedHistory.overlayImage" :src="selectedHistory.overlayImage" alt="热力图" />
              <div v-else class="history-detail__placeholder">无热力图</div>
            </div>
          </div>
        </div>

        <el-descriptions :column="2" border size="small">
          <el-descriptions-item label="PatchCore">
            {{ formatScore(selectedHistory.scores.image_patchcore) }}
          </el-descriptions-item>
          <el-descriptions-item label="邻域分布">
            {{ formatScore(selectedHistory.scores.image_nb) }}
          </el-descriptions-item>
          <el-descriptions-item label="坐标分布">
            {{ formatScore(selectedHistory.scores.image_coor) }}
          </el-descriptions-item>
          <el-descriptions-item label="综合评分">
            {{ formatScore(selectedHistory.scores.image_combined) }}
          </el-descriptions-item>
        </el-descriptions>
      </template>
      <template v-else>
        <el-empty description="未找到记录" />
      </template>
    </el-dialog>
  </el-container>
</template>

<script setup>
import { ElMessage } from "element-plus";
import { computed, onMounted, ref, watch } from "vue";
import ControlPanel from "./components/ControlPanel.vue";
import ImageView from "./components/ImageView.vue";
import NavBar from "./components/NavBar.vue";
import ServerConfig from "./components/ServerConfig.vue";
import html2canvas from "html2canvas";
import jsPDF from "jspdf";

const DEFAULT_TIMEOUT = 30;
const DEFAULT_BACKEND_PORT = 8000;
const ENV_BASE_URL = resolveEnvBaseUrl();

const inputImage = ref(null);
const outputImage = ref(null);
const selectedFile = ref(null);
const showConfig = ref(false);
const showMask = ref(false);
const loading = ref(false);
const boxes = ref([]);
const models = ref([]);
const selectedModel = ref("");
const scores = ref(null);
const heatmaps = ref(null);
const historyRecords = ref([]);
const historyFilter = ref("all");
const historyExportType = ref("all");
const historyExportOptions = [
  { label: "导出全部", value: "all" },
  { label: "只导出正常", value: "normal" },
  { label: "只导出异常", value: "abnormal" },
];
const showHistory = ref(false);
const showHistoryDetail = ref(false);
const selectedHistory = ref(null);
const serverConfig = ref(loadStoredConfig());

const baseUrl = computed(() => {
  const configured = buildBaseUrl(serverConfig.value);
  return configured || ENV_BASE_URL;
});
const navStatus = computed(() => ({
  isConfigured: Boolean(baseUrl.value),
  text: baseUrl.value || "未配置",
}));
const currentModelName = computed(() => {
  if (!selectedModel.value) return "";
  const model = models.value.find((m) => m.model_id === selectedModel.value);
  return model ? (model.display_name || model.model_id) : selectedModel.value;
});

const thresholdValue = computed(() => {
  const raw = Number(serverConfig.value?.threshold);
  return Number.isFinite(raw) && raw >= 0 ? raw : 0.5;
});

const combinedScore = computed(() => {
  const value = scores.value?.image_combined;
  if (value === undefined || value === null) {
    return null;
  }
  const numeric = Number(value);
  return Number.isNaN(numeric) ? null : numeric;
});

const verdict = computed(() => {
  if (combinedScore.value === null) {
    return null;
  }
  return combinedScore.value >= thresholdValue.value;
});


function loadStoredConfig() {
  try {
    const raw = localStorage.getItem("serverConfig");
    return raw ? JSON.parse(raw) : null;
  } catch (error) {
    console.warn("[App] load config failed:", error);
    return null;
  }
}

function normalizeBaseUrl(value) {
  if (!value) return "";
  let input = String(value).trim();
  if (!input) return "";
  if (!/^https?:\/\//i.test(input)) {
    input = `http://${input}`;
  }
  try {
    const url = new URL(input);
    const path = url.pathname.replace(/\/+$/, "");
    return `${url.origin}${path === "/" ? "" : path}`;
  } catch (error) {
    console.warn("[App] invalid base url:", error);
    return "";
  }
}

function resolveEnvBaseUrl() {
  const fromEnv = normalizeBaseUrl(import.meta.env?.VITE_API_BASE_URL);
  if (fromEnv) return fromEnv;

  if (typeof window !== "undefined") {
    const { protocol, hostname, port } = window.location;
    const devPorts = new Set(["", "3000", "5173", "4173", "1420", "8080"]);
    const targetPort = devPorts.has(port) ? String(DEFAULT_BACKEND_PORT) : port;
    const fallback = `${protocol}//${hostname}${targetPort ? `:${targetPort}` : ""}`;
    const normalized = normalizeBaseUrl(fallback);
    if (normalized) {
      return normalized;
    }
  }

  return "";
}

function buildBaseUrl(cfg) {
  if (!cfg?.server) return "";
  let server = String(cfg.server).trim();
  if (!/^https?:\/\//i.test(server)) {
    server = `http://${server}`;
  }
  try {
    const url = new URL(server);
    if (cfg.port) {
      url.port = String(cfg.port);
    }
    const path = url.pathname.replace(/\/+$/, "");
    return `${url.origin}${path === "/" ? "" : path}`;
  } catch (error) {
    console.warn("[App] invalid server url:", error);
    return "";
  }
}

const apiUrl = (path) => {
  const base = baseUrl.value;
  if (!base) return "";
  return `${base}${path}`;
};

const filterHistoryRecords = (records, type) => {
  switch (type) {
    case "normal":
      return records.filter((item) => item.statusText === "正常");
    case "abnormal":
      return records.filter((item) => item.statusText === "异常");
    default:
      return records;
  }
};

const formatDateTime = (date) => {
  try {
    return new Intl.DateTimeFormat("zh-CN", {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(date);
  } catch (error) {
    console.warn("[App] format date failed:", error);
    return date.toISOString();
  }
};

const coerceNumber = (value) => {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : null;
};

const getImageFormat = (dataUrl) => {
  if (typeof dataUrl !== "string") return "PNG";
  const match = dataUrl.match(/^data:image\/([a-zA-Z0-9.+-]+);base64,/);
  if (!match) return "PNG";
  const format = match[1].toLowerCase();
  if (format.includes("png")) return "PNG";
  if (format.includes("jpeg") || format.includes("jpg")) return "JPEG";
  if (format.includes("webp")) return "WEBP";
  return "PNG";
};

const SCORE_EXPLANATIONS = [
  "PatchCore Score: Global deviation between the image embedding and the normal reference set; larger values mean the sample differs strongly overall.",
  "Neighborhood Score: Measures local feature inconsistency against nearby normal patches; large values suggest local regions that do not match normal patterns.",
  "Coordinate Score: Focuses on spatial distribution shifts, highlighting locations whose features are atypical for the normal dataset.",
  "Combined Score: Average of neighborhood and coordinate maps, summarising the strongest anomaly evidence for final decision making.",
];

const filteredHistoryRecords = computed(() =>
  filterHistoryRecords(historyRecords.value, historyFilter.value)
);

const exportableRecords = computed(() =>
  filterHistoryRecords(historyRecords.value, historyExportType.value)
);

const openConfig = () => {
  showConfig.value = true;
};

const openHistory = () => {
  showHistory.value = true;
};

const closeHistory = () => {
  showHistory.value = false;
};

const viewHistoryDetail = (record) => {
  selectedHistory.value = record;
  showHistoryDetail.value = true;
};

const closeHistoryDetail = () => {
  showHistoryDetail.value = false;
  selectedHistory.value = null;
};

const exportHistoryPDF = () => {
  const records = exportableRecords.value;
  if (!records.length) {
    ElMessage.warning("所选范围暂无记录可导出");
    return;
  }
  try {
    const pdf = new jsPDF("p", "mm", "a4");
    const marginLeft = 14;
    records.forEach((record, index) => {
      if (index > 0) {
        pdf.addPage();
      }

      const decisionText =
        record.statusText === "未知"
          ? "Pending"
          : record.isAbnormal
          ? "Abnormal"
          : "Normal";

      pdf.setFont("helvetica", "bold");
      pdf.setFontSize(18);
      pdf.text("Anomaly Detection Report", marginLeft, 18);

      pdf.setFont("helvetica", "normal");
      pdf.setFontSize(11);
      pdf.text(`Generated At: ${record.timestampText}`, marginLeft, 26);
      pdf.text(`Model: ${record.modelName}`, marginLeft, 34);
      pdf.text(`File: ${record.filename}`, marginLeft, 42);
      pdf.text(
        `Decision: ${decisionText} (Score ${formatScore(record.scores.image_combined)} / Threshold ${formatScore(
          thresholdValue.value
        )})`,
        marginLeft,
        50
      );

      pdf.setFontSize(10);
      pdf.text("Original", 20, 64);
      pdf.text("Overlay", 120, 64);

      if (record.originalImage) {
        const format = getImageFormat(record.originalImage);
        pdf.addImage(record.originalImage, format, 10, 68, 90, 90);
      } else {
        pdf.text("No original image", 20, 112);
      }

      if (record.overlayImage) {
        const format = getImageFormat(record.overlayImage);
        pdf.addImage(record.overlayImage, format, 110, 68, 90, 90);
      } else {
        pdf.text("No overlay image", 120, 112);
      }

      let cursorY = 168;
      const lineHeight = 7;
      const metricRows = [
        { label: "PatchCore Score", value: formatScore(record.scores.image_patchcore) },
        { label: "Neighborhood Score", value: formatScore(record.scores.image_nb) },
        { label: "Coordinate Score", value: formatScore(record.scores.image_coor) },
        { label: "Combined Score", value: formatScore(record.scores.image_combined) },
      ];

      pdf.setFont("helvetica", "bold");
      pdf.setFontSize(13);
      pdf.text("Detection Scores", marginLeft, cursorY);
      cursorY += lineHeight;

      pdf.setFont("helvetica", "normal");
      pdf.setFontSize(11);
      metricRows.forEach((item) => {
        pdf.text(`${item.label}: ${item.value}`, marginLeft, cursorY);
        cursorY += lineHeight;
      });

      cursorY += 2;
      pdf.setFont("helvetica", "bold");
      pdf.setFontSize(13);
      pdf.text("Score Explanations", marginLeft, cursorY);
      cursorY += lineHeight;

      pdf.setFont("helvetica", "normal");
      pdf.setFontSize(10);
      SCORE_EXPLANATIONS.forEach((text) => {
        const lines = pdf.splitTextToSize(text, 182);
        pdf.text(lines, marginLeft, cursorY);
        cursorY += lineHeight * lines.length;
      });
    });

    pdf.save("anomaly_history_report.pdf");
    ElMessage.success("历史记录PDF已导出");
  } catch (error) {
    console.error("[App] export history failed:", error);
    ElMessage.error("历史记录PDF导出失败");
  }
};

const handleUpload = (file) => {
  selectedFile.value = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    inputImage.value = e.target?.result || null;
    if (inputImage.value) {
      ElMessage.success("图像已上传，开始检测吧！");
    }
  };
  reader.readAsDataURL(file);
};

const fetchModels = async () => {
  // 尝试使用当前baseUrl，如果没有则使用serverConfig构建临时URL
  let url = apiUrl("/api/models");
  if (!url && serverConfig.value) {
    const tempBase = buildBaseUrl(serverConfig.value);
    if (tempBase) {
      url = `${tempBase}/api/models`;
    }
  }
  
  console.log('[App] fetchModels called, URL:', url);
  
  if (!url) {
    console.warn('[App] No URL available for fetching models');
    return;
  }
  
  try {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`获取模型列表失败：${response.status}`);
    }
    const data = await response.json();
    console.log('[App] Received data:', data);
    console.log('[App] data.models:', data.models);
    console.log('[App] data.models length:', data.models?.length);
    
    models.value = Array.isArray(data.models) ? data.models : [];
    console.log('[App] Updated models.value:', models.value);
    console.log('[App] models.value length:', models.value.length);
    console.log('[App] models.value content:', JSON.stringify(models.value, null, 2));
    
    if (!models.value.length) {
      ElMessage.warning("后端未配置可用模型");
      selectedModel.value = "";
      return;
    }

    const preferred = serverConfig.value?.modelType;
    if (preferred && models.value.some((item) => item.model_id === preferred)) {
      selectedModel.value = preferred;
    } else if (!selectedModel.value || !models.value.some((item) => item.model_id === selectedModel.value)) {
      selectedModel.value = models.value[0].model_id;
    }
    console.log('[App] Selected model:', selectedModel.value);
  } catch (error) {
    console.error('[App] fetchModels error:', error);
    ElMessage.error("无法获取模型列表，请检查后端服务");
  }
};

const ensureConfigReady = () => {
  if (!baseUrl.value) {
    ElMessage.error("请先配置后端服务地址");
    showConfig.value = true;
    return false;
  }
  if (!models.value.length) {
    ElMessage.warning("尚未获取到模型列表，尝试重新加载");
    fetchModels();
    return false;
  }
  if (!selectedModel.value) {
    selectedModel.value = models.value[0]?.model_id || "";
  }
  if (!selectedModel.value) {
    ElMessage.error("未选择有效的检测模型");
    return false;
  }
  return true;
};

const handleDetect = async () => {
  if (!selectedFile.value) {
    ElMessage.warning("请先上传图像");
    return;
  }
  if (!ensureConfigReady()) {
    return;
  }

  loading.value = true;
  const controller = new AbortController();
  let timerId;
  try {
    const timeoutSec = Number(serverConfig.value?.timeout) || DEFAULT_TIMEOUT;
    timerId = setTimeout(() => controller.abort(), timeoutSec * 1000);

    const formData = new FormData();
    formData.append("file", selectedFile.value);

    const detectUrl = apiUrl(`/api/detect?model_id=${encodeURIComponent(selectedModel.value)}`);
    const response = await fetch(detectUrl, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(`检测请求失败：${response.status}`);
    }
    const data = await response.json();
    scores.value = data.scores || null;
    heatmaps.value = data.heatmaps || null;
    const overlay = data.overlay || data.heatmaps?.combined || null;
    outputImage.value = overlay ? `data:image/png;base64,${overlay}` : null;
    showMask.value = false;
    boxes.value = [];

    if (serverConfig.value) {
      serverConfig.value.modelType = selectedModel.value;
      localStorage.setItem("serverConfig", JSON.stringify(serverConfig.value));
    }

    const timestamp = new Date();
    const combinedScoreValue = coerceNumber(data.scores?.image_combined);
    const isAbnormal = combinedScoreValue !== null ? combinedScoreValue >= thresholdValue.value : false;
    const modelInfo = models.value.find((item) => item.model_id === selectedModel.value);
    historyRecords.value.push({
      id: timestamp.getTime(),
      filename: selectedFile.value?.name || "未命名文件",
      statusText: combinedScoreValue === null ? "未知" : isAbnormal ? "异常" : "正常",
      tagType: combinedScoreValue === null ? "info" : isAbnormal ? "danger" : "success",
      isAbnormal,
      combinedScore: combinedScoreValue,
      timestamp,
      timestampText: formatDateTime(timestamp),
      modelId: selectedModel.value,
      modelName: modelInfo?.display_name || modelInfo?.model_id || "未命名模型",
      originalImage: inputImage.value,
      overlayImage: outputImage.value,
      scores: {
        image_patchcore: coerceNumber(data.scores?.image_patchcore),
        image_nb: coerceNumber(data.scores?.image_nb),
        image_coor: coerceNumber(data.scores?.image_coor),
        image_combined: combinedScoreValue,
      },
    });
    if (historyRecords.value.length > 100) {
      historyRecords.value.splice(0, historyRecords.value.length - 100);
    }

    ElMessage.success("检测完成，已生成可视化结果");
  } catch (error) {
    if (error.name === "AbortError") {
      ElMessage.error("请求超时，请检查后端服务或延长超时时间");
    } else {
      console.error("[App] detect failed:", error);
      ElMessage.error("检测失败，请检查后端日志");
    }
  } finally {
    if (timerId) {
      clearTimeout(timerId);
    }
    loading.value = false;
  }
};

const handleExportPDF = async () => {
  if (!outputImage.value || !scores.value) {
    ElMessage.warning("��������Ϻ�ٴ�ʵ�����");
    return;
  }

  const el = document.querySelector(".image-view");
  if (!el) {
    ElMessage.error("�޷�׼�����չʾ�����");
    return;
  }

  try {
    const canvas = await html2canvas(el, { scale: 2, backgroundColor: "#ffffff" });
    const imgData = canvas.toDataURL("image/png");
    const pdf = new jsPDF("p", "mm", "a4");
    const marginLeft = 14;
    const now = new Date();
    const timestamp =
      [
        now.getFullYear(),
        String(now.getMonth() + 1).padStart(2, "0"),
        String(now.getDate()).padStart(2, "0"),
      ].join("-") +
      " " +
      [String(now.getHours()).padStart(2, "0"), String(now.getMinutes()).padStart(2, "0")].join(":");
    const modelInfo = models.value.find((item) => item.model_id === selectedModel.value);
    const modelName = modelInfo?.display_name || selectedModel.value || "N/A";
    const decisionText =
      verdict.value === null ? "Pending" : verdict.value ? "Abnormal" : "Normal";

    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(18);
    pdf.text("Anomaly Detection Report", marginLeft, 18);

    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(11);
    pdf.text(`Generated At: ${timestamp}`, marginLeft, 26);
    pdf.text(`Model: ${modelName}`, marginLeft, 34);
    pdf.text(
      `Decision: ${decisionText} (Score ${formatScore(combinedScore.value)} / Threshold ${formatScore(
        thresholdValue.value
      )})`,
      marginLeft,
      42
    );

    pdf.addImage(imgData, "PNG", 10, 50, 190, 110);

    let cursorY = 168;
    const lineHeight = 7;
    const metricRows = [
      { label: "PatchCore Score", value: formatScore(scores.value?.image_patchcore) },
      { label: "Neighborhood Score", value: formatScore(scores.value?.image_nb) },
      { label: "Coordinate Score", value: formatScore(scores.value?.image_coor) },
      { label: "Combined Score", value: formatScore(scores.value?.image_combined) },
    ];

    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(13);
    pdf.text("Detection Scores", marginLeft, cursorY);
    cursorY += lineHeight;

    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(11);
    metricRows.forEach((item) => {
      pdf.text(`${item.label}: ${item.value}`, marginLeft, cursorY);
      cursorY += lineHeight;
    });

    cursorY += 2;
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(13);
    pdf.text("Score Explanations", marginLeft, cursorY);
    cursorY += lineHeight;

    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(10);
    const explanations = [
      "PatchCore Score: Global deviation between the image embedding and the normal reference set; larger values mean the sample differs strongly overall.",
      "Neighborhood Score: Measures local feature inconsistency against nearby normal patches; large values suggest local regions that do not match normal patterns.",
      "Coordinate Score: Focuses on spatial distribution shifts, highlighting locations whose features are atypical for the normal dataset.",
      "Combined Score: Average of neighborhood and coordinate maps, summarising the strongest anomaly evidence for final decision making.",
    ];

    explanations.forEach((text) => {
      const lines = pdf.splitTextToSize(text, 182);
      pdf.text(lines, marginLeft, cursorY);
      cursorY += lineHeight * lines.length;
    });

    pdf.save("anomaly_report.pdf");
    ElMessage.success("�ѵ��� PDF ����");
  } catch (error) {
    console.error("[App] export pdf failed:", error);
    ElMessage.error("PDF ����ʧ��");
  }
};

const handleClear = () => {
  inputImage.value = null;
  outputImage.value = null;
  selectedFile.value = null;
  boxes.value = [];
  scores.value = null;
  heatmaps.value = null;
  showMask.value = false;
  ElMessage.info("预览已清空");
};

const saveServerConfig = (config) => {
  serverConfig.value = { ...(config || {}) };
  
  // 如果用户在配置中选择了模型，立即更新 selectedModel
  if (config.modelType) {
    selectedModel.value = config.modelType;
  }
  
  showConfig.value = false;
  fetchModels();
};

const formatScore = (value) => {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "--";
  }
  return Number(value).toFixed(3);
};

onMounted(() => {
  if (baseUrl.value) {
    fetchModels();
  }
});

watch(baseUrl, (value) => {
  if (value) {
    fetchModels();
  } else {
    models.value = [];
    selectedModel.value = "";
  }
});

</script>

<style scoped>
:global(body) {
  margin: 0;
  background: #f0f4ff;
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
}

.app-container {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  position: relative;
  overflow: hidden;
  background: radial-gradient(circle at top left, #eef3ff, transparent 55%),
    radial-gradient(circle at bottom right, #f4f9ff, transparent 50%),
    linear-gradient(180deg, #f7f9ff 0%, #f0f4ff 100%);
}

.app-background {
  position: absolute;
  width: 320px;
  height: 320px;
  border-radius: 50%;
  filter: blur(120px);
  opacity: 0.45;
  z-index: 0;
}

.app-background--one {
  top: -120px;
  left: -80px;
  background: #7fa6ff;
}

.app-background--two {
  bottom: -140px;
  right: -60px;
  background: #80ffd3;
}

.app-header {
  position: sticky;
  top: 0;
  z-index: 2;
  background: transparent;
  padding: 20px 32px 12px;
}

.main-content {
  flex: 1;
  display: flex;
  justify-content: center;
  align-items: stretch;
  padding: 20px 32px 32px;
  z-index: 1;
}

.workspace {
  width: 100%;
  max-width: 1200px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 24px;
}

.workspace__intro {
  background: rgba(255, 255, 255, 0.65);
  border: 1px solid rgba(123, 135, 187, 0.15);
  border-radius: 18px;
  padding: 24px 28px;
  box-shadow: 0 20px 45px -28px rgba(42, 66, 126, 0.35);
  backdrop-filter: blur(12px);
}

.workspace__intro h1 {
  font-size: 26px;
  font-weight: 700;
  color: #1a2550;
  margin-bottom: 6px;
}

.workspace__intro p {
  color: #4a5699;
  font-size: 15px;
  margin: 0;
}


.score-alert {
  margin-bottom: 16px;
}

.score-card {
  border-radius: 18px;
  overflow: hidden;
}

.score-card__header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  font-weight: 600;
  color: #1a2550;
}

.score-card__header small {
  font-size: 12px;
  color: #6c76a5;
}

.history-detail__meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 18px;
}

.history-dialog__header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  font-weight: 600;
  color: #1a2550;
}

.history-dialog__title {
  display: flex;
  align-items: center;
  gap: 12px;
}

.history-dialog__actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.history-dialog__select {
  width: 150px;
}

.history-detail__title {
  font-size: 18px;
  font-weight: 600;
  color: #1a2550;
}

.history-detail__subtitle {
  color: #6c76a5;
  font-size: 12px;
  margin-top: 4px;
}

.history-detail__images {
  display: flex;
  gap: 16px;
  margin-bottom: 20px;
  flex-wrap: wrap;
}

.history-detail__image-block {
  flex: 1 1 260px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.history-detail__image-label {
  font-size: 12px;
  color: #6c76a5;
}

.history-detail__image-holder {
  background: rgba(246, 249, 255, 0.9);
  border: 1px solid rgba(122, 146, 212, 0.18);
  border-radius: 12px;
  padding: 12px;
  min-height: 220px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.history-detail__image-holder img {
  max-width: 100%;
  max-height: 240px;
  object-fit: contain;
  border-radius: 8px;
}

.history-detail__placeholder {
  color: #9ba5d0;
  font-size: 13px;
}

:deep(.el-descriptions__body) {
  background: rgba(255, 255, 255, 0.92);
}

:deep(.el-overlay) {
  z-index: 3000 !important;
}

:deep(.el-dialog) {
  z-index: 3001 !important;
  border-radius: 18px;
  overflow: hidden;
}

@media (max-width: 1200px) {
  .workspace {
    max-width: 1000px;
  }
}

@media (max-width: 992px) {
  .main-content {
    padding: 16px 20px 24px;
  }

  .workspace__intro {
    padding: 20px 22px;
  }

  .workspace__intro h1 {
    font-size: 24px;
  }
}

@media (max-width: 768px) {
  .app-header {
    padding: 16px 20px 8px;
  }

  .workspace__intro {
    border-radius: 16px;
  }
}
</style>

