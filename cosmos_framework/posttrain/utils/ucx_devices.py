# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Emit node-local UCX settings for the standard Ray launcher."""

from __future__ import annotations

import fcntl
import ipaddress
import os
import shlex
import socket
import struct
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

from cosmos_framework.posttrain.utils.nixl_preflight import cuda_family, runtime_cuda_flavor


@dataclass(frozen=True)
class Gid:
    index: int
    address: str
    netdev: str
    roce_v2: bool


@dataclass(frozen=True)
class RdmaPort:
    device: str
    port: int
    link_layer: str
    gids: tuple[Gid, ...]
    pci_path: str = ""
    physical_function: str | None = None

    @property
    def name(self) -> str:
        return f"{self.device}:{self.port}"


def _read(path: Path) -> str:
    return path.read_text().strip()


def discover_rdma_ports(sysfs_root: Path = Path("/sys")) -> tuple[list[RdmaPort], list[str]]:
    """Read active ports and their GID-to-netdev mappings in this container's namespace."""
    ports: list[RdmaPort] = []
    notes: list[str] = []
    for device in sorted((sysfs_root / "class/infiniband").glob("*")):
        inactive_ports = 0
        for port in sorted((device / "ports").glob("*")):
            try:
                if _read(port / "state").split(":", 1)[0].strip() != "4":
                    inactive_ports += 1
                    continue
                link_layer = _read(port / "link_layer")
                gids = []
                for entry in sorted((port / "gids").glob("*")):
                    try:
                        address = _read(entry)
                        if ipaddress.IPv6Address(address).is_unspecified:
                            continue
                        ethernet = link_layer == "Ethernet"
                        gids.append(
                            Gid(
                                int(entry.name),
                                address,
                                _read(port / "gid_attrs/ndevs" / entry.name) if ethernet else "",
                                _read(port / "gid_attrs/types" / entry.name) == "RoCE v2" if ethernet else False,
                            )
                        )
                    except (OSError, ValueError) as exc:
                        notes.append(f"{device.name}:{port.name}: cannot inspect GID {entry.name}: {exc}")
                pci = device / "device"
                ports.append(
                    RdmaPort(
                        device.name,
                        int(port.name),
                        link_layer,
                        tuple(gids),
                        str(pci.resolve()) if pci.exists() else "",
                        str((pci / "physfn").resolve()) if (pci / "physfn").exists() else None,
                    )
                )
            except (OSError, ValueError) as exc:
                notes.append(f"{device.name}:{port.name}: cannot inspect port: {exc}")
        if inactive_ports:
            notes.append(f"{device.name}: skipped {inactive_ports} inactive ports")
    return ports, notes


def _routable_gid(gid: Gid) -> bool:
    try:
        address = ipaddress.IPv6Address(gid.address)
    except ipaddress.AddressValueError:
        return False
    effective = address.ipv4_mapped or address
    # Private IPv4 and IPv6 ULA are normal cluster addresses; is_global would reject them.
    return bool(gid.roce_v2 and gid.netdev) and not (
        effective.is_unspecified or effective.is_link_local or effective.is_loopback or effective.is_multicast
    )


def _usable_gids(port: RdmaPort) -> tuple[Gid, ...]:
    return tuple(gid for gid in port.gids if _routable_gid(gid))


def select_devices(ports: list[RdmaPort], tcp_device: str) -> tuple[str, ...]:
    """Prefer dedicated RDMA rails and reject nodes that could only use TCP."""
    selected = [
        port
        for port in ports
        if (port.link_layer == "InfiniBand" and port.gids) or (port.link_layer == "Ethernet" and _usable_gids(port))
    ]
    dedicated = [
        port
        for port in selected
        if port.link_layer == "InfiniBand" or all(gid.netdev != tcp_device for gid in _usable_gids(port))
    ]
    if dedicated:
        selected = dedicated
    # Suppress only the physical function of a selected, usable VF, never unrelated PFs.
    parents = {port.physical_function for port in selected if port.physical_function}
    selected = [port for port in selected if not port.pci_path or port.pci_path not in parents]
    for port in selected:
        netdevs = {gid.netdev for gid in _usable_gids(port)}
        if len(netdevs) > 1:
            raise ValueError(
                f"{port.name} has ambiguous RoCE networks: {sorted(netdevs)}; check the node configuration"
            )
    if not selected:
        raise ValueError("no usable RDMA ports; refusing TCP-only NIXL startup")
    return (*sorted(port.name for port in selected), tcp_device)


def roce_subnets(ports: list[RdmaPort], devices: tuple[str, ...]) -> tuple[str, ...]:
    """Constrain UCX's per-port GID auto-selection to the discovered non-link-local addresses."""
    subnets = set()
    for port in ports:
        if port.name not in devices:
            continue
        for gid in _usable_gids(port):
            address = ipaddress.IPv6Address(gid.address)
            effective = address.ipv4_mapped or address
            subnets.add(f"{effective}/{effective.max_prefixlen}")
    return tuple(sorted(subnets))


def interface_ipv4(name: str) -> str:
    """The primary IPv4 address of interface ``name``.

    SIOCGIFADDR avoids an iproute2 dependency in the training images. Raises the kernel's
    ``OSError``: ENODEV for a missing interface, EADDRNOTAVAIL for one without an IPv4 address.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        response = fcntl.ioctl(probe.fileno(), 0x8915, struct.pack("256s", name.encode()))  # SIOCGIFADDR
    return socket.inet_ntoa(response[20:24])


def tcp_device_for_peer(head_ip: str) -> str:
    """Resolve the routed IPv4 source to an interface, including a head routing to itself.

    UDP connect only asks the kernel for a route; it sends no packet. Ambiguous/secondary-address
    mappings fail closed.
    """
    address = ipaddress.IPv4Address(head_ip)
    if address.is_loopback or address.is_unspecified or address.is_multicast or address.is_link_local:
        raise ValueError(f"POSTTRAIN_HEAD_IP must be a routable IPv4 address, got {head_ip}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((head_ip, 9))
        source = probe.getsockname()[0]
    matches = []
    for _, name in socket.if_nameindex():
        if name == "lo":
            continue
        try:
            if interface_ipv4(name) == source:
                matches.append(name)
        except OSError:
            continue
    if len(matches) != 1:
        raise ValueError(f"cannot map routed source {source} for {head_ip} to one primary IPv4 interface: {matches}")
    return matches[0]


def main() -> None:
    try:
        tcp_device = tcp_device_for_peer(os.environ["POSTTRAIN_HEAD_IP"])
        ports, notes = discover_rdma_ports()
        devices = select_devices(ports, tcp_device)
        module_dir = Path(sysconfig.get_path("purelib")) / f"nixl_{cuda_family(runtime_cuda_flavor())}.libs/ucx"
        if not module_dir.is_dir():
            raise ValueError(f"NIXL UCX module directory missing: {module_dir}")
    except (KeyError, OSError, ValueError) as exc:
        raise SystemExit(f"NIXL automatic setup failed: {exc}") from exc
    for note in notes:
        print(f"NIXL device discovery: {note}", file=sys.stderr)
    print(f"NIXL device discovery on {socket.gethostname()}: {','.join(devices)}", file=sys.stderr)
    # Image defaults can force TCP, so replace them after discovering this container's devices.
    environment = {
        "UCX_NET_DEVICES": ",".join(devices),
        "UCX_TLS": "rc_mlx5,dc_mlx5,cuda_copy,cuda_ipc,sm,self,tcp",
        "UCX_MODULE_DIR": str(module_dir),
        "UCX_MAX_RMA_RAILS": "4",
        "UCX_CUDA_IPC_ENABLE_MNNVL": "yes",
    }
    print("unset UCX_IB_GID_INDEX UCX_IB_ROCE_SUBNETS")
    subnets = roce_subnets(ports, devices)
    if subnets:
        environment["UCX_IB_ROCE_SUBNETS"] = ",".join(subnets)
    for key, value in environment.items():
        print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
