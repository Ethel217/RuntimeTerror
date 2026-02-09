from flask import Flask, render_template

def create_app():
    app = Flask(__name__, template_folder="../blueprints/templates", static_folder="../blueprints/static")

    # Register blueprints (routers)
    from blueprints.routes.match import match_bp
    app.register_blueprint(match_bp)

    # Root page
    import json
    @app.get("/")
    def index():
        with open("blueprints/jobs.json", "r") as f:
            jobs = json.load(f)
        return render_template("jobboard.html", jobs=jobs)

    return app