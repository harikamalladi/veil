// Three real runs of Veil + Gemini 3.5 Flash-Lite, saved on 2026-12-23. Every person and number is made up.
// A text is a list of parts: plain words, or [stand-in, real value].
export const EXAMPLES = [
  {
    "name": "Bank complaint",
    "message": [
      "I'm ",
      [
        "Person_1",
        "Kavya Reddy"
      ],
      ". ₹4,200 left my account ",
      [
        "58970203557736",
        "50100482917736"
      ],
      " twice today, both times to the UPI ID ",
      [
        "upi1@okexample",
        "quickmart@okaxis"
      ],
      ". Please write to the bank for me, and ask them to call ",
      [
        "+91 99767 15500",
        "+91 91622 95224"
      ],
      " or email ",
      [
        "email1@example.com",
        "kavya.reddy@example.com"
      ],
      "."
    ],
    "reply": [
      "Dear bank, I am ",
      [
        "Person_1",
        "Kavya Reddy"
      ],
      ". Rupees 4,200 left my account ",
      [
        "58970203557736",
        "50100482917736"
      ],
      " twice today, both times to UPI ID ",
      [
        "upi1@okexample",
        "quickmart@okaxis"
      ],
      ". Please investigate these unauthorized transactions immediately and call me at ",
      [
        "+91 99767 15500",
        "+91 91622 95224"
      ],
      " or email me at ",
      [
        "email1@example.com",
        "kavya.reddy@example.com"
      ],
      "."
    ]
  },
  {
    "name": "Tax question",
    "message": [
      "My name is ",
      [
        "Person_1",
        "Arjun Mehta"
      ],
      " and my PAN is ",
      [
        "PWPPZ0256P",
        "ZQEPV2646R"
      ],
      ". I left ",
      [
        "Org_1",
        "Bluepeak Textiles"
      ],
      " in June, but they only have my old email, ",
      [
        "email1@example.com",
        "arjun.mehta@example.com"
      ],
      ". Which tax form do I need from them, and what should I say?"
    ],
    "reply": [
      "Hello, my name is ",
      [
        "Person_1",
        "Arjun Mehta"
      ],
      ", PAN ",
      [
        "PWPPZ0256P",
        "ZQEPV2646R"
      ],
      ". I left ",
      [
        "Org_1",
        "Bluepeak Textiles"
      ],
      " in June and need my Form Sixteen for tax filing. Please update my contact details from ",
      [
        "email1@example.com",
        "arjun.mehta@example.com"
      ],
      " to my new address and send the document promptly."
    ]
  },
  {
    "name": "Rent message",
    "message": [
      "Write to my landlord, ",
      [
        "Person_1",
        "Rohith Kumar"
      ],
      ". I've sent the ₹32,000 rent to ",
      [
        "upi1@okexample",
        "rohith.kumar@oksbi"
      ],
      ", and my Aadhaar number for the agreement is ",
      [
        "8172 8024 6896",
        "3588 1399 8697"
      ],
      ". He can call me on ",
      [
        "+91 99767 15500",
        "+91 99422 44763"
      ],
      ". Sign it from ",
      [
        "Person_2",
        "Meera Nair"
      ],
      "."
    ],
    "reply": [
      "Dear ",
      [
        "Person_1",
        "Rohith Kumar"
      ],
      ", I have sent the ₹32,000 rent to ",
      [
        "upi1@okexample",
        "rohith.kumar@oksbi"
      ],
      ", and my Aadhaar number for the agreement is ",
      [
        "8172 8024 6896",
        "3588 1399 8697"
      ],
      ". You can call me on ",
      [
        "+91 99767 15500",
        "+91 99422 44763"
      ],
      " if needed. Best regards, ",
      [
        "Person_2",
        "Meera Nair"
      ],
      "."
    ]
  }
];

// One example per label: [label, real value, stand-in], made by Veil's own make_stand_in().
export const LABEL_ROWS = [
  ["PERSON", "Meera Nair", "Person_1"],
  ["ORG", "Bluepeak Textiles", "Org_1"],
  ["ADDRESS", "14B Palm Residency, Indiranagar", "Address_1"],
  ["PHONE", "+91 99422 44763", "+91 99767 15500"],
  ["EMAIL", "meera.nair@example.com", "email1@example.com"],
  ["DOB", "14 March 1996", "DOB_1"],
  ["BANK_ACCOUNT", "50100482917736", "01009535507736"],
  ["CARD_NUMBER", "4242 4242 4242 4242", "4897 0203 5556 4242"],
  ["AADHAAR", "3588 1399 8697", "8172 8024 6896"],
  ["PAN", "ZQEPV2646R", "PWPPZ0256P"],
  ["UPI_ID", "meera.nair@oksbi", "upi1@okexample"],
  ["PASSPORT", "N4829173", "U8553802"],
  ["IP_ADDRESS", "203.0.113.180", "192.0.2.1"],
  ["API_KEY", "bp_live_9fK2xQ7LmT4v", "API_KEY_1"],
  ["PASSWORD", "Monsoon#4471", "PASSWORD_1"],
  ["OTHER_ID", "SR48201937", "ID_1"],
];
