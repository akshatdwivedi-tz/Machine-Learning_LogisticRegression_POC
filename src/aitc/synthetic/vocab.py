"""Invented vocabulary for SYNTHETIC tickets. Nothing here comes from real tickets.

Two label systems are defined so tenants can have different taxonomies.
Sentences may contain the slots {product}, {code}, {order}, {amount}, {dept}.

v2 (wider wording): each category has many subjects and sentences, and they include
the everyday words real tickets use ("bug", "error", "broken", "not working"), so the
model learns meaning-bearing words and not only a handful of template phrases.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    """Subjects and body sentences that signal one category."""

    subjects: tuple[str, ...]
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class Taxonomy:
    """A tenant's label system and the hidden routing rule behind it."""

    topics: dict[str, Topic]
    priorities: tuple[str, ...]  # exactly four, lowest to highest
    groups: tuple[str, ...]
    route: dict[str, str]  # category -> group
    escalation_group: str | None  # takes some tickets of the highest priority


PRODUCTS = ("Zento Cloud", "Brightdesk", "Orbit Pay", "Fernhill Portal", "Kitewave")
DEPARTMENTS = ("sales", "finance", "operations", "design", "support")
OPENERS = ("Hello team,", "Hi,", "Good morning,", "Hello support,", "Hi there,", "Hey,", "Dear support team,")
CLOSERS = (
    "Thanks for your help.",
    "Please let me know.",
    "Regards.",
    "Thank you.",
    "Looking forward to your reply.",
    "Thanks in advance.",
    "Appreciate your support.",
)
FILLER = (
    "I am using {product} on my laptop.",
    "This is for our {dept} department.",
    "I first noticed it earlier today.",
    "A colleague has seen the same thing.",
    "I have attached nothing yet but can send more details.",
    "It was working fine last week.",
    "I am using the latest version of {product}.",
    "Several people in {dept} are affected.",
)

# Urgency wording per priority rank (0 = lowest ... 3 = highest), shared by all tenants.
# NOTE: "asap" and "urgent" are placed at rank 2 (High). Whether ASAP should mean High or
# Critical is a business policy; change it here and regenerate if your teams label it differently.
URGENCY = (
    (
        "No rush, whenever you have time.",
        "This is a minor annoyance, not blocking anything.",
        "Just a small note for later.",
        "It can wait until next week.",
        "Low priority, no hurry at all.",
        "Only a cosmetic thing, please look when convenient.",
        "Nothing is blocked, just letting you know.",
        "Happy to wait for the next release.",
    ),
    (
        "It is affecting my work a little.",
        "I would appreciate an answer this week.",
        "It is a bit inconvenient for the team.",
        "Please look at it in the next few days.",
        "It slows us down but we have a workaround.",
        "Normal priority, please handle in the usual order.",
        "Could someone check this soon.",
        "It is annoying but not stopping us.",
    ),
    (
        "This is blocking my team today.",
        "Please prioritise this, customers are affected.",
        "We need a fix as soon as possible.",
        "This is urgent for us.",
        "Please fix this asap.",
        "Need this sorted out asap please.",
        "High priority, a client is waiting on this.",
        "We cannot work properly until this is resolved today.",
    ),
    (
        "Production is down and we are losing money.",
        "Everything has stopped, this is an emergency.",
        "All our users are affected right now, please respond immediately.",
        "Critical outage, we need help right away.",
        "Complete system failure, nobody can work at all.",
        "Severe incident, the whole company is blocked right now.",
        "Emergency: we are losing customers every minute this stays broken.",
        "P1 situation, please escalate immediately.",
    ),
)

# Short tags people put in the TITLE, per urgency rank. Empty string = no tag.
URGENCY_TAGS = (
    ("(no rush)", "low priority", "when you can"),
    ("", "", "please check"),
    ("asap", "urgent", "ASAP please", "needs fixing today"),
    ("URGENT - outage", "critical", "emergency", "down right now"),
)

TAXONOMY_A = Taxonomy(
    topics={
        "Billing": Topic(
            subjects=("Charged twice for invoice {order}", "Refund still not received", "Question about my latest invoice",
                      "Wrong amount on {order}", "Update card on file", "Payment failed", "Need a receipt for {order}",
                      "Billing issue on my account", "Subscription renewed by mistake", "Overcharged this month",
                      "Cancel my subscription and refund", "Invoice missing VAT details", "Double payment taken",
                      "Pricing question for the annual plan"),
            sentences=("I was billed {amount} twice for the same subscription.",
                       "The invoice shows {amount} but my plan costs less.",
                       "Please refund the duplicate payment.",
                       "My card was declined although it has funds.",
                       "I need a copy of the invoice for my accounting team.",
                       "I was charged after I cancelled my subscription.",
                       "The payment went through but there is no receipt.",
                       "Can you explain this charge of {amount} on my statement?",
                       "My refund of {amount} has still not arrived.",
                       "I want to switch to annual billing and need a new invoice.",
                       "The amount on my bill is higher than the quote I was given.",
                       "Please update the billing address and payment method on file.",
                       "A tax line is missing from the invoice we received.",
                       "We were billed for seats we no longer use.",
                       "The payment keeps failing at checkout."),
        ),
        "Login Access": Topic(
            subjects=("Cannot log in after password reset", "Account locked", "Two-factor code not arriving",
                      "Error {code} when signing in", "Reset link expired", "Locked out of my account",
                      "Forgot my password", "Unable to sign in", "Login not working", "SSO login fails",
                      "Need access to the {product} workspace", "Password reset email missing",
                      "Authentication failed", "Permission denied when opening the portal"),
            sentences=("The password reset email never reaches my inbox.",
                       "I keep getting error {code} on the sign in page.",
                       "My account was locked after several attempts.",
                       "The verification code does not arrive on my phone.",
                       "I cannot access the {product} dashboard.",
                       "I forgot my password and the reset link has expired.",
                       "It says my credentials are invalid but I am sure they are right.",
                       "I am locked out and cannot log in to my account.",
                       "Single sign on redirects me back to the login page.",
                       "I was removed from the workspace and need my access restored.",
                       "The two-factor app shows a code that is always rejected.",
                       "I get permission denied when I try to open the admin area.",
                       "My new colleague cannot sign in with the invite link.",
                       "The login page just keeps loading and never lets me in.",
                       "I changed my email address and now I cannot authenticate."),
        ),
        "Bug Report": Topic(
            subjects=("Export button does nothing", "Page crashes on save", "Report shows wrong totals",
                      "Error {code} on dashboard", "Search returns no results", "Bug in the {product} dashboard",
                      "Found a bug while saving", "Something is broken after the update", "App keeps crashing",
                      "Feature not working as expected", "Button is not responding", "Data not saving",
                      "Issue with the report page", "Glitch in the {product} editor"),
            sentences=("Clicking save freezes the page and I lose my changes.",
                       "The totals on the report do not match the data.",
                       "Since the last update the export produces an empty file.",
                       "The app throws error {code} every time I open settings.",
                       "Search shows no results even for items I just created.",
                       "There is a bug that makes the page crash when I click the button.",
                       "Something broke after the latest release and the screen stays blank.",
                       "The form does not save and shows an unknown error.",
                       "Filters on the list page are not working any more.",
                       "The page loads very slowly and sometimes times out.",
                       "I found an issue where the numbers change after a refresh.",
                       "The mobile view is broken and the menu overlaps the content.",
                       "Uploading a file fails with a server error.",
                       "The dashboard shows wrong values compared to yesterday.",
                       "It was fixed before but the same defect is back again."),
        ),
        "Feature Request": Topic(
            subjects=("Please add dark mode", "Request: bulk edit", "Suggestion for calendar view",
                      "Can you support CSV import?", "Add a mobile app", "Feature request for reports",
                      "Would be great to have notifications", "Idea: custom fields", "Enhancement: keyboard shortcuts",
                      "Please support {product} integration", "Can we get an export to PDF?",
                      "Wish list: saved filters", "Improvement suggestion for search", "Request for an API option"),
            sentences=("It would help us a lot if you added dark mode.",
                       "We would like to edit many records at once.",
                       "Could you add an option to import data from CSV?",
                       "A calendar view would make planning easier.",
                       "Our team would love a mobile version.",
                       "It would be great to have email notifications for new items.",
                       "Please consider adding custom fields to the form.",
                       "An integration with {product} would save us hours every week.",
                       "Can you add keyboard shortcuts for the common actions?",
                       "We would like to save our filters and reuse them.",
                       "A way to export reports as PDF would be very useful.",
                       "It would be nice if the list could be sorted by more columns.",
                       "Is there a plan to support multiple languages?",
                       "Please add an option to schedule reports automatically.",
                       "I have a suggestion that would improve the onboarding screen."),
        ),
        "Shipping": Topic(
            subjects=("Order {order} not delivered", "Wrong item received", "Tracking not updating",
                      "Change delivery address for {order}", "Package arrived damaged", "Where is my parcel",
                      "Delivery is late", "Parcel lost in transit", "Item missing from my shipment",
                      "Need to return an item", "Courier did not deliver", "Shipping cost question for {order}",
                      "Package stuck in customs", "Delivered to the wrong address"),
            sentences=("My order {order} was due last week and has not arrived.",
                       "I received a different item than the one I ordered.",
                       "The tracking page has not changed for five days.",
                       "Please update the delivery address before it ships.",
                       "The box arrived damaged and the product is broken.",
                       "My parcel has not been delivered and the courier cannot find it.",
                       "The shipment is late and nobody has told me why.",
                       "One item from my order is missing from the package.",
                       "I would like to return the product and get a prepaid label.",
                       "The package was delivered to a neighbour, not to me.",
                       "Tracking says delivered but I never received anything.",
                       "The delivery driver left the parcel outside and it is gone.",
                       "Can you tell me when my order will ship?",
                       "The package has been stuck at the same depot for a week.",
                       "I ordered two items but only one arrived."),
        ),
    },
    priorities=("Low", "Medium", "High", "Critical"),
    groups=("Finance Team", "Identity Team", "Engineering", "Product", "Logistics", "Escalations"),
    route={"Billing": "Finance Team", "Login Access": "Identity Team", "Bug Report": "Engineering",
           "Feature Request": "Product", "Shipping": "Logistics"},
    escalation_group="Escalations",
)

TAXONOMY_B = Taxonomy(
    topics={
        "Hardware": Topic(
            subjects=("Laptop will not boot", "Monitor flickering", "Keyboard keys stuck",
                      "Docking station not detected", "Battery drains quickly", "Broken laptop screen",
                      "Mouse not working", "Printer is offline", "Headset has no sound", "Need a new charger",
                      "Computer is overheating", "USB ports stopped working"),
            sentences=("My laptop shows a black screen when I press the power button.",
                       "The external monitor flickers every few minutes.",
                       "Several keys on my keyboard have stopped working.",
                       "The docking station is not detected by my machine.",
                       "The battery only lasts an hour now.",
                       "The laptop screen is cracked after I dropped it.",
                       "My mouse stopped responding and replacing the battery did not help.",
                       "The office printer shows offline and nothing prints.",
                       "The headset has no sound in calls although it is plugged in.",
                       "My charger is broken and the laptop will not charge.",
                       "The computer gets very hot and the fan is loud.",
                       "None of the USB ports on my machine recognise devices."),
        ),
        "Software": Topic(
            subjects=("Application crashes on startup", "Licence expired for {product}", "Cannot install update",
                      "Spreadsheet tool is very slow", "Need software installed", "Software bug after update",
                      "Program freezes when opening files", "Error {code} when launching the app",
                      "Please install a licence for {product}", "Antivirus blocking an application",
                      "Browser extension not working", "Email client will not sync"),
            sentences=("The application closes by itself right after it opens.",
                       "My licence for {product} shows as expired.",
                       "The update fails with error {code} during installation.",
                       "The spreadsheet takes minutes to open large files.",
                       "Please install the design tool on my computer.",
                       "Since the latest update the program freezes whenever I open a file.",
                       "The app shows error {code} and then quits.",
                       "I need a licence for {product} to finish my project.",
                       "The antivirus keeps blocking the program I need for work.",
                       "The browser extension stopped working after the last update.",
                       "My email client does not sync new messages any more.",
                       "There is a bug in the software that corrupts the exported file."),
        ),
        "Network": Topic(
            subjects=("VPN keeps disconnecting", "No internet in meeting room", "Wi-Fi is very slow",
                      "Cannot reach shared drive", "Error {code} connecting to VPN", "Network outage on our floor",
                      "Cannot connect to the office Wi-Fi", "Website is not loading", "Slow internet connection",
                      "Remote desktop not connecting", "DNS problem", "Ethernet port is dead"),
            sentences=("The VPN drops every ten minutes and I have to reconnect.",
                       "There is no internet connection in the third floor meeting room.",
                       "The Wi-Fi in our area is extremely slow.",
                       "I cannot open the shared drive from home.",
                       "The VPN client shows error {code} when connecting.",
                       "The whole floor lost its network connection this morning.",
                       "My laptop does not see the office Wi-Fi network any more.",
                       "Some websites do not load although the internet seems to work.",
                       "Remote desktop times out when I try to connect to my work machine.",
                       "Pages take a very long time to load on our network.",
                       "The ethernet port at my desk does not give any connection.",
                       "Name resolution fails for our internal sites."),
        ),
        "Onboarding": Topic(
            subjects=("New joiner needs laptop", "Create accounts for new hire",
                      "Access for contractor starting Monday", "Setup email for new team member",
                      "Badge and desk for new employee", "Onboarding checklist for a new starter",
                      "Prepare equipment for a new colleague", "New employee needs system access",
                      "Intern starts next week", "Set up accounts for a new manager"),
            sentences=("A new colleague joins on Monday and needs a laptop.",
                       "Please create email and chat accounts for our new hire.",
                       "A contractor starts next week and needs system access.",
                       "We need a desk phone and badge for the new employee.",
                       "Please prepare a standard setup for the new starter.",
                       "Our new manager starts in two days and needs all the usual accounts.",
                       "An intern joins next week, please arrange a laptop and logins.",
                       "Could you set up the new joiner with the standard software?",
                       "A new team member needs access to the shared folders and tools.",
                       "Please add the new hire to the correct mailing lists and groups."),
        ),
    },
    priorities=("P4", "P3", "P2", "P1"),
    groups=("Service Desk", "Network Ops", "Desktop Support"),
    route={"Hardware": "Desktop Support", "Software": "Service Desk", "Network": "Network Ops",
           "Onboarding": "Service Desk"},
    escalation_group=None,
)
