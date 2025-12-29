import reflex as rx

config = rx.Config(
    app_name="labkit_webui",
    plugins=[
        rx.plugins.SitemapPlugin(),
        rx.plugins.TailwindV4Plugin(),
    ]
)