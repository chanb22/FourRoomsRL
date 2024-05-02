make:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	echo "Run source .venv/bin/activate to activate this venv"

clean:
	rm -rf .venv __pycache__
