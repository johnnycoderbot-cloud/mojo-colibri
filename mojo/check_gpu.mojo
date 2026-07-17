from std.gpu.host import DeviceContext


def main() raises:
    var context = DeviceContext()
    print("Mojo GPU:", context.name())
