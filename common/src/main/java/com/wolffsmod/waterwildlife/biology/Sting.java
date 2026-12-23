package com.wolffsmod.waterwildlife.biology;

/** What the tentacles of a jellyfish do to a person who touches them, from the medical reports on its species. */
public enum Sting
{
    /** Too weak to be felt through human skin. */
    HARMLESS(0.0F),
    /** Itches like a nettle. */
    MILD(1.0F),
    /** Burns for hours and leaves weals. */
    PAINFUL(1.0F),
    /** Makes the whole body ill: cramps, nausea, weakness. */
    SEVERE(3.0F),
    /** Can stop the heart within minutes. A single touch leaves a healthy player barely alive, a second one kills. */
    DEADLY(6.0F);

    private final float damage;

    Sting(float damage)
    {
        this.damage = damage;
    }

    /** Of the touch itself, in half hearts. What the venom does comes on top. */
    public float damage()
    {
        return this.damage;
    }

    public boolean isFelt()
    {
        return this != HARMLESS;
    }
}
