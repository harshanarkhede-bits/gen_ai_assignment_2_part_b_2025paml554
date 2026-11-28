"""Shared enums and domain constants for the AKS/Docker SRE prompt pipeline."""

from enum import Enum


class Environment(str, Enum):
    PROD = "prod"
    STAGING = "staging"
    DEV = "dev"


class Severity(str, Enum):
    SEV1 = "SEV1"
    SEV2 = "SEV2"
    SEV3 = "SEV3"
    SEV4 = "SEV4"


class IncidentCategory(str, Enum):
    CONTAINER_RUNTIME = "container_runtime"
    AKS_CONTROL_PLANE = "aks_control_plane"
    NETWORKING_INGRESS = "networking_ingress"
    STORAGE_CSI = "storage_csi"
    CICD_IMAGE_REGISTRY = "cicd_image_registry"
    SECURITY_RBAC = "security_rbac"
    OUT_OF_SCOPE = "out_of_scope"


class RoutingTeam(str, Enum):
    PLATFORM_SRE = "platform-sre"
    AKS_INFRA = "aks-infra"
    APP_RUNTIME = "app-runtime"
    NETOPS = "netops"
    SECOPS = "secops"
    UNASSIGNED = "unassigned"
