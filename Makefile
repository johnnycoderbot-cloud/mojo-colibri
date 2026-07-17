.PHONY: all glm portable test check cuda-test metal-test vulkan-test openvino-test clean install uninstall

all glm portable test check cuda-test metal-test vulkan-test openvino-test clean install uninstall:
	$(MAKE) -C c $@
