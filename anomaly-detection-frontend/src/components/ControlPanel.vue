<template>
  <section class="control-panel">
    <div class="control-panel__card">
      <div v-if="currentModelName" class="control-panel__row control-panel__row--single">
        <div class="model-display">
          <span class="model-display__label">当前模型：</span>
          <span class="model-display__name">{{ currentModelName }}</span>
        </div>
      </div>

      <div class="control-panel__row control-panel__row--buttons">
        <el-upload action="#" :show-file-list="false" :before-upload="beforeUpload">
          <el-button type="primary" size="large" :disabled="loading" class="upload-btn">
            上传图像
          </el-button>
        </el-upload>

        <el-button
          type="success"
          size="large"
          :loading="loading"
          @click="$emit('detect')"
          class="detect-btn"
        >
          {{ loading ? detectLabel.loading : detectLabel.idle }}
        </el-button>

        <el-button
          type="warning"
          size="large"
          @click="$emit('export-pdf')"
          class="export-btn"
        >
          导出 PDF
        </el-button>

        <el-button
          type="danger"
          size="large"
          plain
          @click="$emit('clear')"
          class="clear-btn"
        >
          清除图片
        </el-button>
      </div>
    </div>
  </section>
</template>

<script setup>
import { ref, watch } from "vue";

const props = defineProps({
  loading: Boolean,
  currentModelName: {
    type: String,
    default: "",
  },
});

const emit = defineEmits(["upload", "detect", "export-pdf", "clear"]);

const detectLabel = {
  loading: "\u68c0\u6d4b\u4e2d...",
  idle: "\u5f00\u59cb\u68c0\u6d4b",
};

// Pass file to parent and stop the default upload behavior.
const beforeUpload = (file) => {
  emit("upload", file);
  return false;
};
</script>

<style scoped>
.control-panel {
  width: 100%;
}

.control-panel__card {
  width: 100%;
  max-width: 1100px;
  margin: 0 auto;
  background: rgba(255, 255, 255, 0.88);
  border-radius: 20px;
  border: 1px solid rgba(149, 160, 214, 0.18);
  box-shadow: 0 24px 45px -32px rgba(18, 42, 102, 0.4);
  backdrop-filter: blur(10px);
  padding: 20px 26px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.control-panel__row {
  width: 100%;
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  justify-content: center;
}

.model-display {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 12px 20px;
  background: linear-gradient(135deg, rgba(95, 129, 255, 0.08), rgba(111, 155, 255, 0.05));
  border-radius: 14px;
  border: 1px solid rgba(95, 129, 255, 0.2);
}

.model-display__label {
  font-size: 14px;
  color: #5c6aa7;
  font-weight: 500;
}

.model-display__name {
  font-size: 15px;
  color: #2c3660;
  font-weight: 600;
}

.control-panel__card .el-button {
  min-width: 140px;
  border-radius: 14px;
  font-size: 15px;
  font-weight: 600;
  padding: 14px 24px;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.control-panel__card .el-button:hover {
  transform: translateY(-2px);
}

.upload-btn {
  background: linear-gradient(135deg, #5f81ff, #8fa8ff);
  border: none;
  box-shadow: 0 16px 22px -20px rgba(86, 115, 255, 0.8);
}

.upload-btn.is-disabled {
  opacity: 0.65;
  cursor: not-allowed;
  transform: none;
  box-shadow: none;
}

.detect-btn {
  background: linear-gradient(135deg, #2fd8b2, #17b38a);
  border: none;
  box-shadow: 0 20px 24px -24px rgba(13, 174, 139, 0.85);
  color: #fff;
}

.detect-btn:focus-visible {
  box-shadow: 0 0 0 3px rgba(47, 216, 178, 0.3);
}

.export-btn {
  background: linear-gradient(135deg, #ffc15c, #ff9a3c);
  border: none;
  color: #3a2600;
  box-shadow: 0 18px 24px -24px rgba(255, 154, 60, 0.9);
}

.clear-btn {
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid rgba(255, 99, 99, 0.4);
  color: #ff6b6b;
}

.clear-btn:hover {
  background: rgba(255, 107, 107, 0.12);
  border-color: rgba(255, 107, 107, 0.65);
}

@media (max-width: 640px) {
  .control-panel__row--buttons {
    justify-content: stretch;
  }

  .control-panel__row--buttons .el-upload,
  .control-panel__row--buttons .el-button {
    flex: 1 1 100%;
  }

  .model-display {
    width: 100%;
  }
}
</style>
