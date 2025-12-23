<template>
  <div class="image-view">
    <div class="image-panel">
      <div class="panel-header">
        <div>
          <h3>输入图像</h3>
          <p>原始上传图像实时预览</p>
        </div>
        <el-button type="danger" size="small" text :disabled="!inputImage" @click="$emit('clear')">
          清除
        </el-button>
      </div>
      <div class="image-box fixed">
        <img v-if="inputImage" :src="inputImage" alt="输入图像" />
        <div v-else class="placeholder">
          <div class="placeholder-icon">📤</div>
          <p>请上传待检测的图像</p>
        </div>
      </div>
    </div>

    <div class="image-panel output">
      <div class="panel-header">
        <div>
          <h3>检测结果</h3>
          <p>自动标注疑似异常区域</p>
        </div>
        <el-tag v-if="boxes?.length && !loading" type="success" effect="dark" size="small">
          {{ boxes.length }} 处异常
        </el-tag>
      </div>

      <div class="image-box fixed" id="output-box">
        <template v-if="loading">
          <div class="loading-container">
            <el-icon :size="36" class="loading-icon">
              <Loading />
            </el-icon>
            <div class="loading-text">检测中，请稍候...</div>
          </div>
        </template>

        <template v-else>
          <div v-if="outputImage" class="output-container">
            <img ref="imgRef" :src="outputImage" alt="检测结果" />
            <canvas v-if="showMask !== false" ref="canvasRef" class="overlay"></canvas>
          </div>
          <div v-else class="placeholder">
            <div class="placeholder-icon">🛰️</div>
            <p>等待检测结果</p>
          </div>
        </template>
      </div>
    </div>
  </div>
</template>

<script setup>
import { Loading } from "@element-plus/icons-vue";
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";

const props = defineProps({
  inputImage: String,
  outputImage: String,
  showMask: {
    type: Boolean,
    default: true,
  },
  boxes: {
    type: Array,
    default: () => [],
  },
  loading: Boolean,
});

const canvasRef = ref(null);
const imgRef = ref(null);

const drawBoxes = () => {
  const canvas = canvasRef.value;
  const img = imgRef.value;

  if (!canvas || !img) return;

  const ctx = canvas.getContext("2d");
  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!props.boxes?.length || props.showMask === false) {
    return;
  }

  ctx.lineWidth = 2;
  ctx.strokeStyle = "rgba(255, 99, 99, 0.95)";
  ctx.font = "13px 'Segoe UI', 'Microsoft YaHei', sans-serif";
  ctx.fillStyle = "rgba(255, 99, 99, 0.95)";

  props.boxes.forEach((box, i) => {
    ctx.strokeRect(box.x, box.y, box.width, box.height);
    const label = `#${i + 1} ${(box.score * 100).toFixed(0)}%`;
    ctx.fillText(label, box.x + 4, box.y - 6);
  });
};

const scheduleDraw = async () => {
  await nextTick();
  drawBoxes();
};

const handleResize = () => {
  if (!props.outputImage) return;
  scheduleDraw();
};

watch(
  () => props.boxes,
  () => scheduleDraw(),
  { deep: true }
);

watch(
  () => props.outputImage,
  () => scheduleDraw()
);

watch(
  () => props.showMask,
  () => scheduleDraw()
);

onMounted(() => {
  window.addEventListener("resize", handleResize);
});

onBeforeUnmount(() => {
  window.removeEventListener("resize", handleResize);
});
</script>

<style scoped>
.image-view {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 28px;
  align-items: stretch;
}

.image-panel {
  background: rgba(255, 255, 255, 0.88);
  border-radius: 20px;
  padding: 20px 22px;
  border: 1px solid rgba(151, 162, 220, 0.18);
  box-shadow: 0 26px 48px -32px rgba(30, 60, 128, 0.35);
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.image-panel.output {
  background: rgba(255, 255, 255, 0.95);
}

.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  margin-bottom: 18px;
}

.panel-header h3 {
  font-size: 18px;
  font-weight: 700;
  color: #213058;
  margin: 0;
}

.panel-header p {
  margin: 6px 0 0;
  color: #7180b9;
  font-size: 13px;
}

.panel-header .el-button {
  min-width: 60px;
}

.panel-header :deep(.el-tag) {
  border-radius: 10px;
}

.image-box {
  position: relative;
  display: flex;
  justify-content: center;
  align-items: center;
  background: linear-gradient(145deg, #f6f8ff, #eef2ff);
  border-radius: 16px;
  overflow: hidden;
  border: 1px dashed rgba(123, 137, 193, 0.35);
}

.image-box.fixed {
  flex: 0 0 360px;
  height: 360px;
  width: 100%;
}

.image-box img {
  width: 100%;
  height: 100%;
  border-radius: 16px;
  object-fit: contain;
  transition: transform 0.3s ease;
  box-shadow: 0 18px 28px -30px rgba(28, 56, 115, 0.6);
}

.image-box img:hover {
  transform: scale(1.02);
}

.placeholder {
  text-align: center;
  color: #8b96c8;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  font-size: 15px;
}

.placeholder-icon {
  font-size: 28px;
}

.output-container {
  position: relative;
  width: 100%;
  height: 100%;
}

.overlay {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}

.loading-container {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  width: 100%;
  height: 100%;
  color: #254d84;
}

.loading-icon {
  animation: spin 1.3s linear infinite;
}

.loading-text {
  font-size: 15px;
}

@keyframes spin {
  0% {
    transform: rotate(0);
  }
  100% {
    transform: rotate(360deg);
  }
}

@media (max-width: 960px) {
  .image-view {
    gap: 24px;
  }
}

@media (max-width: 640px) {
  .image-box.fixed {
    height: 280px;
  }

  .panel-header {
    flex-direction: column;
    align-items: flex-start;
  }

  .panel-header .el-button {
    align-self: flex-end;
  }
}
</style>
