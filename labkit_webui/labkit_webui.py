import reflex as rx
from pathlib import Path
import numpy as np
from typing import List, Any, Literal, Dict, Optional, Tuple
from labkit_webui.adapters.quantify_adapter import (
    get_all_runs,
    parse_run,
    get_dataset,
    get_metadata,
    draw_figure,
    quantify_2d_figure,
)
from datetime import datetime
import xarray as xr
import plotly.express as px
import plotly.graph_objects as go

import asyncio
from watchfiles import awatch

base_dir = Path("/home/machine4/LSY_NEW/quantify-data")


experiments = [
    x for x in base_dir.iterdir() if (x.is_dir() and not x.name.startswith("."))
]


class State(rx.State):
    """App state to manage sidebar behavior and active menu."""

    collapsed: bool = False
    active: str = "dashboard"

    def toggle_sidebar(self):
        self.collapsed = not self.collapsed

    def set_active(self, key: str):
        self.active = key


class ActiveRunState(rx.State):
    is_active: bool = False
    active_run_info: dict | None = None
    full_run_path: Path | None = None

    @rx.event
    def set_active_run(self, run_info):
        # print(run_info)
        self.active_run_info = run_info
        self.is_active = True

        self.full_run_path = Path(run_info["run_path"])

        yield UpdataFigureState.set_run_path(self.full_run_path)
        return FigureState.set_figures(self.full_run_path)
        # print(self.dataset)

    @rx.var
    def get_run_name(self) -> str:
        if self.full_run_path is None:
            return "Labkit Webui"
        return self.full_run_path.name


class ExperimentState(rx.State):
    exp_name: str | None = None
    exp_set: bool = False
    runs: List[str] | None = None
    run_infos: List[dict] | None = None

    @rx.event
    def set_exp_name(self, exp_name: str):
        self.exp_name = exp_name
        self.exp_set = True
        return ExperimentState.load_runs

    @rx.event
    def load_runs(self):
        if self.exp_name is None:
            self.runs = None
            return
        exp_path = base_dir / self.exp_name
        runs_paths = get_all_runs(exp_path)
        # print(runs_paths)
        self.runs = [str(x) for x in runs_paths]

        return ExperimentState.get_run_infos

    @rx.event
    def get_run_infos(self):
        run_infos = []
        for i, run_path in enumerate(self.runs):
            try:
                info = parse_run(Path(run_path))
                info["run_path"] = str(run_path)
                run_infos.append(info)
            except Exception as e:
                # 跳过无法解析的run
                continue
        run_infos.sort(key=lambda x: x["time"])
        for i in range(len(run_infos)):
            run_infos[i]["id"] = i
        # print(run_infos[:3])
        self.run_infos = run_infos

    @rx.event
    def select_run(self, run_id):
        # print("happy from ", run_id)
        return ActiveRunState.set_active_run(self.run_infos[run_id])


class FigureState(rx.State):
    has_figure: bool = False
    data_set: xr.Dataset | None = None
    run_path: Path | str | None = None
    dset_figures: Dict[int, go.Figure] | None = None
    figure_type: Literal["amp", "phase", "original"] = "amp"
    fig_range: Dict[int, Tuple[float, float]] = {}

    @rx.event
    def set_figures(self, run_path):
        self.run_path = run_path
        return FigureState.load_fig_data

    @rx.event
    def load_fig_data(self):
        dataset = get_dataset(self.run_path)
        self.data_set = dataset
        self.has_figure = True

        return FigureState.rx_draw

    @rx.event
    def rx_draw(self):
        self.dset_figures = {
            i: fig for i, fig in enumerate(draw_figure(self.data_set, self.figure_type))
        }
        # for key, value in self.dset_figures.items():
        #     self.fig_range[key] = (np.nanmin(value['data'][0]['values']), np.nanmax(value['data'][0]['values']))
        # print(self.fig_range)
        print(self.dset_figures)

    @rx.event
    def set_figure_type(self, fig_type):
        # print(fig_type)
        self.figure_type = fig_type

        return FigureState.rx_draw





class UpdataFigureState(rx.State):
    update_period: float = 1.0
    is_toggled: bool = False
    _n_tasks: int = 0
    run_path: str | Path | None = None

    _stop_event: Optional[asyncio.Event] = None
    _worker_task: Optional[asyncio.Task] = None

    @rx.event
    def set_run_path(self, run_path):
        self.run_path = run_path

    @rx.event(background=True)
    async def update_fig(self):
        # 把持锁的临界区压到很小，且绝不在持锁时休眠
        async with self:
            if self._n_tasks > 0:
                return
            self._n_tasks += 1
            self._stop_event = asyncio.Event()
            stop_event = self._stop_event
            run_path = self.run_path
            period = float(self.update_period)

        if not run_path:
            async with self:
                self._n_tasks = max(0, self._n_tasks - 1)
                self._stop_event = None
            return

        # 单槽队列：高频变更被合并，不会越积越多
        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=1)

        async def producer():
            try:
                async for _changes in awatch(run_path, stop_event=stop_event):
                    # 把“有更新”这个事实投到队列里；已满就丢弃，达到合并目的
                    if not queue.full():
                        queue.put_nowait(object())
                    # 若已被关闭，尽快退出
                    if stop_event.is_set():
                        break
            except Exception:
                # 生产者错误时也要结束消费者
                stop_event.set()

        async def consumer():
            last_emit = 0.0
            try:
                while not stop_event.is_set():
                    # 等待一条“有更新”的信号
                    try:
                        await asyncio.wait_for(queue.get(), timeout=period)
                    except asyncio.TimeoutError:
                        # 长时间无变更也可以定期刷新，可选
                        pass

                    # 节流：距离上次触发未到期则等待剩余时间
                    now = asyncio.get_event_loop().time()
                    remaining = period - (now - last_emit)
                    if remaining > 0:
                        # 用等待 stop_event 的方式“睡觉”，可被立即打断
                        try:
                            await asyncio.wait_for(stop_event.wait(), timeout=remaining)
                            break  # 被停止
                        except asyncio.TimeoutError:
                            pass

                    # 触发一次前端数据更新
                    yield FigureState.load_fig_data
                    last_emit = asyncio.get_event_loop().time()

                    # 若已经被切到停止，退出
                    async with self:
                        if not self.is_toggled:
                            break
            finally:
                stop_event.set()

        # 并发跑生产者和消费者；消费者里有真正的节流逻辑
        try:
            prod_task = asyncio.create_task(producer())
            async for _ in consumer():
                # consumer 里通过 yield 返回事件，这里无需额外处理
                pass
            await prod_task
        finally:
            async with self:
                self._n_tasks = max(0, self._n_tasks - 1)
                self._stop_event = None

    @rx.event
    def toggle_running(self):
        self.is_toggled = not self.is_toggled
        if self.is_toggled:
            return UpdataFigureState.update_fig
        if self._stop_event is not None:
            self._stop_event.set()


def show_run_info(run_info: dict):
    """Show a person in a table row."""
    return rx.table.row(
        rx.table.cell(run_info["time"]),
        rx.table.cell(run_info["run_name"]),
        rx.table.cell(run_info["random"]),
        on_click=lambda: ExperimentState.select_run(run_info["id"]),
        cursor="pointer",  # 鼠标变成手型
        _hover={"bg": "#F5F5F5"},  # 悬停时背景色
        _active={"bg": "#E2E8F0"},  # 点击时背景色（按钮按下效果）
        transition="background 0.1s ease",  # 平滑过渡
    )


def foreach_table_example():
    return rx.table.root(
        rx.table.header(
            rx.table.row(
                rx.table.column_header_cell("开始时间"),
                rx.table.column_header_cell("名称"),
                rx.table.column_header_cell("随机id"),
            ),
        ),
        rx.table.body(rx.foreach(ExperimentState.run_infos, show_run_info)),
        width="100%",
        # padding="20px",
        height="600px",
        variant="surface",
        align="center",
        justify="center",
    )


def runs_data_editor():
    columns = [
        {
            "title": "开始时间",
            "id": "time",
            "type": "str",
        },
        {
            "title": "名称",
            "id": "run_name",
            "type": "str",
        },
        {
            "title": "随机id",
            "id": "random",
            "type": "str",
        },
    ]
    return rx.data_editor(
        columns=columns,
        data=ExperimentState.run_rows,  # <- list[list], 与上面列顺序对应
        width="100%",
        height="600px",
        border="1px solid #E2E8F0",
        border_radius="8px",
    )


# --- UI Primitives ---------------------------------------------------------

NAV_ITEMS = [
    ("dashboard", "仪表盘"),
    ("projects", "项目"),
    ("logs", "日志"),
    ("settings", "设置"),
]


def nav_item(key: str, label: str) -> rx.Component:
    is_active = State.active == key
    return rx.hstack(
        rx.box(
            width="6px",
            height="24px",
            border_radius="6px",
            bg=rx.cond(is_active, "#4C6FFF", "transparent"),
        ),
        rx.text(label, weight="medium"),
        align="center",
        spacing="3",
        padding_y="8px",
        padding_x="10px",
        border_radius="10px",
        cursor="pointer",
        on_click=State.set_active(key),
        _hover={"bg": "#F5F7FB"},
        bg=rx.cond(is_active, "#EEF3FF", "transparent"),
    )


def experiment_selecter(experiments: List[Path]) -> rx.Component:
    return rx.vstack(
        # rx.text(),
        rx.select(
            [x.name for x in experiments],
            width="100%",
            placeholder="请选择实验：",
            on_change=lambda x: ExperimentState.set_exp_name(x),
        ),
        padding="20px",
        width="100%",  # vstack 自己也要占满父容器
    )


def sidebar() -> rx.Component:
    """Left sidebar with collapse toggle and nav items."""
    width_open = "460px"
    width_closed = "72px"

    return rx.box(
        # Outer container
        rx.vstack(
            # Header / brand
            rx.hstack(
                rx.cond(
                    State.collapsed,
                    rx.box(),
                    rx.text("Labkit Webui", size="4", weight="bold"),
                ),
                rx.cond(State.collapsed, None, rx.spacer()),
                rx.icon_button(
                    rx.cond(
                        State.collapsed,
                        rx.icon(tag="panel-right-close"),
                        rx.icon(tag="panel-left-close"),
                    ),
                    variant="soft",
                    on_click=State.toggle_sidebar,
                    aria_label="toggle sidebar",
                ),
                align="center",
                width="100%",
                padding_x="10px",
                padding_y="12px",
            ),
            # Nav
            rx.cond(State.collapsed, None, experiment_selecter(experiments)),
            # runs_data_editor(),
            rx.cond(
                State.collapsed,
                None,
                rx.cond(
                    ExperimentState.exp_set,
                    rx.box(
                        rx.auto_scroll(foreach_table_example()),
                        padding="20px",
                        width="100%",
                    ),
                    None,
                ),
            ),
            rx.spacer(),
            # Footer / Account
            rx.vstack(
                rx.hstack(
                    rx.avatar(name="Baker", size="2"),
                    rx.cond(
                        State.collapsed, rx.box(), rx.text("Baker", weight="medium")
                    ),
                    align="center",
                ),
                padding="10px",
                width="100%",
            ),
            height="100%",
            spacing="2",
        ),
        position="sticky",
        top="0",
        height="100vh",
        border_right="1px solid #E6E8EB",
        bg="white",
        width=rx.cond(State.collapsed, width_closed, width_open),
        transition="width 0.2s ease",
        overflow="hidden",
    )


# --- Content Panel ---------------------------------------------------------


def _content_header() -> rx.Component:
    return rx.hstack(
        rx.hstack(
            rx.icon(tag="layout-dashboard"),
            rx.heading(ActiveRunState.get_run_name, size="5"),
            align="center",
            spacing="2",
        ),
        rx.spacer(),
        rx.hstack(
            rx.text("Sidebar:"),
            rx.switch(
                checked=rx.cond(State.collapsed, False, True),
                on_change=State.toggle_sidebar,
                size="2",
            ),
            align="center",
            spacing="2",
        ),
        align="center",
        padding_y="14px",
        padding_x="16px",
        border_bottom="1px solid #E6E8EB",
        bg="white",
        position="sticky",
        top="0",
        z_index="10",
    )


def _panel_body() -> rx.Component:
    # Demo content swaps based on active menu
    return rx.vstack(
        # rx.vstack(
        #     content_map.get(State.active, content_map["dashboard"]),
        #     placeholder,
        #     width="100%",
        #     max_width="1200px",
        #     margin_x="auto",
        #     padding="16px",
        #     spacing="4",
        # ),
        rx.cond(
            FigureState.has_figure,
            rx.vstack(
                rx.vstack(
                    rx.text("图片类型:"),
                    rx.radio(
                        ["amp", "phase", "original"],
                        value=FigureState.figure_type,
                        on_change=FigureState.set_figure_type,
                    ),
                    padding="15px",
                ),
                rx.button(
                    rx.cond(UpdataFigureState.is_toggled, "停止更新", "开始更新"),
                    on_click=UpdataFigureState.toggle_running,
                ),
                rx.hstack(
                    rx.foreach(FigureState.dset_figures, lambda x: rx.plotly(data=x[1])),
                    padding="10px",
                    spaceing=2,
                ),
            ),
            None,
        ),
    )


def content_panel() -> rx.Component:
    return rx.box(
        _content_header(),
        rx.scroll_area(_panel_body(), type="hover"),
        bg="#F8FAFC",
        height="100vh",
        width="100%",
        overflow="hidden",
    )


# --- Page Layout -----------------------------------------------------------


def index() -> rx.Component:
    return rx.hstack(
        sidebar(),
        content_panel(),
        spacing="0",
        align="start",
        height="100vh",
        width="100%",
        bg="#F8FAFC",
    )


app = rx.App(theme=rx.theme(appearance="light"))
app.add_page(index, title="Labkit Webui")
# app.compile()  # Uncomment if running in legacy versions
