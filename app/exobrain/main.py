import argparse
import sys
from exobrain.commands import chat, save_html, save_url

def main():
    parser = argparse.ArgumentParser(description="Exobrain - your digital assistant")
    subparsers = parser.add_subparsers(dest='command', help="Sub-command to execute.")

    # Add 'save' subcommand
    save_parser = subparsers.add_parser('save', help="Save a file or URL")
    save_parser.add_argument('destination', nargs='?', help="The destination to save (filename or URL)")

    # Launch chat interface if no arguments are provided
    if len(sys.argv) == 1:
        chat()
    else:
        args = parser.parse_args()
        if args.command == 'save':
            _save(args.destination)
        else:
            print('Unknown command. Use -h for help.')
            parser.print_help()

def _save(destination):
    if not destination:
        print("Reading from stdin (not yet implemented)")
    elif destination.startswith('http://') or destination.startswith('https://'):
        save_url(destination)
    elif destination.endswith('.html'):
        save_html(destination)
    else:
        print(f"Saving file: {destination} (not yet implemented)")