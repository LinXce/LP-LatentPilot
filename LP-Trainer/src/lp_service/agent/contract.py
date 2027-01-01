"""Typed inputs shared by the JSON CLI and stdio tools. No executable or arbitrary file operations."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..graph_limits import MAX_EDGES, MAX_NODES

Kind = Literal["model", "dataset", "workflow"]
RecordId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
NodeId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,96}$")]
Index = Annotated[int, Field(ge=0, le=255)]
Revision = Annotated[int, Field(gt=0, lt=2**53)]
Name = Annotated[str, Field(min_length=1, max_length=120)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Listing(Input):
    kind: Kind
    q: str = Field(default="", max_length=120)
    offset: int = Field(default=0, ge=0, le=2**31 - 1)
    sort: Literal["updated", "accessed", "name"] = "updated"


class Browse(Input):
    ref: str = Field(pattern=r"^@", max_length=4096)
    q: str = Field(default="", max_length=120)
    offset: int = Field(default=0, ge=0, le=2**31 - 1)


class Lookup(Input):
    id: RecordId


class Check(Lookup):
    revision: Revision
    group: Index | None = None
    target: NodeId | None = None
    full: bool = Field(default=False, description="完整预检会读取全部权重做校验，可能较慢。不会下载或训练。")


class Catalog(Input):
    base_model: str = "moss_image_base"
    adapter: str = "lora"
    node: NodeId | None = Field(default=None, description="节点类型，例如 train、dataset 或 optimizer")


class Binding(Lookup):
    revision: Revision
    group: Index | None = Field(default=None, description="路径组下标，从 0 开始。省略时使用主组。")


class NodeEdit(Input):
    kind: NodeId | None = Field(default=None, description="新增时必填。已有节点不能更换类型。")
    params: dict[str, Any] = Field(default_factory=dict, description="只传要修改的键，null 清除显式值")
    use: Binding | None = Field(default=None, description="模型、普通数据集、配对图片分别填入 model、subset、slider")
    label: str | None = Field(default=None, max_length=120)
    x: float | None = Field(default=None, gt=-1e7, lt=1e7)
    y: float | None = Field(default=None, gt=-1e7, lt=1e7)


class Edge(Input):
    source: NodeId
    target: NodeId
    port: NodeId
    out: NodeId | None = Field(default=None, description="默认与目标端口 port 同名")

    def link(self):
        return {"source": self.source, "target": self.target, "port": self.port, "out": self.out or self.port}


class Group(Input):
    name: str = Field(min_length=1, max_length=80)
    params: dict[str, Any]


class Collection(Input):
    primary: Index = 0
    paired: bool = Field(default=False, description="配对图片按负向、正向排列，均为递归读取的目录")
    caption: str = Field(default="", max_length=4096, description="配对两端共用的中性描述")
    entries: list[Group] = Field(min_length=1, max_length=256)
    note: str = Field(default="", max_length=2048)


class Change(Input):
    """Omit id and revision to create. Supply both to edit or copy. No delete operation."""

    kind: Kind
    name: Name | None = None
    id: RecordId | None = None
    revision: Revision | None = None
    as_copy: bool = Field(default=False, description="另存副本，需要新名称和源条目版本")
    restore_revision: Revision | None = Field(default=None, description="将本工具备份的旧版恢复为新版本")
    params: dict[str, Any] = Field(default_factory=dict, description="模型或数据集的增量参数，null 表示清除")
    group: Index | None = None
    collection: Collection | None = Field(default=None, description="新建或整体替换模型路径组、数据集组")
    nodes: dict[NodeId, NodeEdit] = Field(default_factory=dict, max_length=MAX_NODES)
    remove_nodes: list[NodeId] = Field(default_factory=list, max_length=MAX_NODES)
    connect: list[Edge] = Field(default_factory=list, max_length=MAX_EDGES)
    disconnect: list[Edge] = Field(default_factory=list, max_length=MAX_EDGES)
    target: NodeId | None = None


REQUESTS = {
    "about": Input,
    "schema": Input,
    "roots": Input,
    "catalog": Catalog,
    "browse": Browse,
    "list": Listing,
    "get": Lookup,
    "check": Check,
    "plan": Change,
    "apply": Change,
}
