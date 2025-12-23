<template>  <el-dialog
    v-model="visible"
    title="远程服务器配置"
    width="560px"
    class="server-config"
    :close-on-click-modal="false"
  >
    <div class="dialog-copy">
      设置后端服务连接信息，保障检测请求能够顺利转发给推理引擎。
    </div>

    <el-form ref="formRef" label-width="110px" :model="config" :rules="rules" class="config-form">
      <el-form-item label="服务器地址" prop="server">
        <el-input
          v-model="config.server"
          placeholder="例如：http://127.0.0.1"
          clearable
        />
      </el-form-item>

      <el-form-item label="端口号" prop="port">
        <el-input-number
          v-model="config.port"
          :min="1"
          :max="65535"
          controls-position="right"
        />
      </el-form-item>

      <el-form-item label="请求超时 (秒)" prop="timeout">
        <el-input-number
          v-model="config.timeout"
          :min="1"
          :max="300"
          controls-position="right"
        />
      </el-form-item>

      <el-form-item label="模型类型" prop="modelType">
        <el-select
          v-model="config.modelType"
          placeholder="选择检测模型"
          clearable
          style="width: 100%"
          popper-class="model-select-dropdown"
        >
          <el-option
            v-for="item in props.models"
            :key="item.model_id"
            :label="item.display_name"
            :value="item.model_id"
          >
          </el-option>
        </el-select>
      </el-form-item>

      <el-form-item label="匹配阈值" prop="threshold">
        <el-input-number v-model="config.threshold" :min="0" :max="1" :step="0.01" />
      </el-form-item>
    </el-form>

    <template #footer>
      <div class="dialog-footer">
        <el-button @click="onClose">取消</el-button>
        <el-button type="primary" @click="onSave">保存配置</el-button>
      </div>
    </template>
  </el-dialog>
</template>

<script setup>
import { ElMessage } from "element-plus";
import { nextTick, onMounted, ref, watch } from "vue";

const props = defineProps({
  modelValue: {
    type: Boolean,
    default: false,
  },
  models: {
    type: Array,
    default: () => [],
  },
});

const emit = defineEmits(["update:modelValue", "save", "fetch-models"]);

const visible = ref(props.modelValue);
const formRef = ref(null);
const config = ref({
  server: `${window.location.protocol}//${window.location.hostname}`,
  port: 8000,
  timeout: 60,
  modelType: "",
  threshold: 0.5,
});

const rules = {
  server: [{ required: true, message: "请填写服务器地址", trigger: "blur" }],
  port: [{ type: "number", required: true, message: "请填写端口号", trigger: "change" }],
  timeout: [{ type: "number", required: true, message: "请设置超时时间", trigger: "change" }],
  threshold: [{ type: "number", required: true, message: "请设置阈值", trigger: "change" }],
};

const loadConfig = () => {
  try {
    const raw = localStorage.getItem("serverConfig");
    if (raw) {
      const parsed = JSON.parse(raw);
      // Only merge non-empty values
      if (parsed.server && String(parsed.server).trim()) {
        config.value.server = parsed.server;
      }
      if (parsed.port) {
        config.value.port = parsed.port;
      }
      if (parsed.timeout) {
        config.value.timeout = parsed.timeout;
      }
      if (parsed.modelType) {
        config.value.modelType = parsed.modelType;
      }
      if (parsed.threshold !== undefined && parsed.threshold !== null) {
        config.value.threshold = parsed.threshold;
      }
    }
    // Fallback to auto-detected host if server is still empty
    if (!config.value.server || !String(config.value.server).trim()) {
      config.value.server = `${window.location.protocol}//${window.location.hostname}`;
    }
  } catch (error) {
    console.warn("[ServerConfig] parse config failed", error);
  }
};

watch(
  () => props.modelValue,
  (value) => {
    visible.value = value;
  }
);

watch(visible, (value) => {
  emit("update:modelValue", value);
  if (value) {
    loadConfig();
    nextTick(() => {
      emit("fetch-models");
      formRef.value?.clearValidate();
    });
  }
});

const onClose = () => {
  visible.value = false;
};

const onSave = () => {
  formRef.value?.validate((valid) => {
    if (!valid) {
      ElMessage.warning("请完善配置信息");
      return;
    }
    localStorage.setItem("serverConfig", JSON.stringify(config.value));
    ElMessage.success("配置已保存");
    emit("save", { ...config.value });
    visible.value = false;
  });
};

onMounted(() => {
  loadConfig();
});
</script>

<style scoped>
.server-config :deep(.el-dialog__header) {
  background: linear-gradient(135deg, #1c2d66, #2b4e9a);
  color: #fff;
  padding: 18px 24px;
}

.server-config :deep(.el-dialog__title) {
  font-size: 18px;
  font-weight: 600;
}

.server-config :deep(.el-dialog__body) {
  background: #f6f8ff;
  padding: 24px 28px 10px;
}

.dialog-copy {
  margin-bottom: 18px;
  color: #5c6aa7;
  font-size: 14px;
  line-height: 1.6;
  background: rgba(255, 255, 255, 0.85);
  padding: 12px 14px;
  border-radius: 14px;
  border: 1px solid rgba(169, 181, 240, 0.25);
}

.config-form :deep(.el-form-item__label) {
  color: #2c3660;
  font-weight: 500;
}

.config-form :deep(.el-input__wrapper),
.config-form :deep(.el-input-number) {
  border-radius: 12px;
  box-shadow: none;
  border: 1px solid rgba(129, 141, 198, 0.3);
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.config-form :deep(.el-input__wrapper.is-focus),
.config-form :deep(.el-input__wrapper:hover),
.config-form :deep(.el-input-number:hover),
.config-form :deep(.el-input-number.is-focus) {
  border-color: #5f81ff;
  box-shadow: 0 0 0 3px rgba(95, 129, 255, 0.18);
}

.dialog-footer {
  display: flex;
  justify-content: flex-end;
  gap: 12px;
  padding: 0 8px 12px;
}

.dialog-footer .el-button {
  border-radius: 12px;
  padding: 10px 20px;
}

.dialog-footer .el-button--primary {
  background: linear-gradient(135deg, #5f81ff, #6f9bff);
  border: none;
}
</style>

<style>
/* 非 scoped 样式，确保下拉框选项可见 */
.model-select-dropdown {
  z-index: 9999 !important;
}

.model-select-dropdown .el-select-dropdown__item {
  display: block !important;
  visibility: visible !important;
  opacity: 1 !important;
}
</style>
