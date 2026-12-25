package com.wolffsmod.waterwildlife.platform;

import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.Component;

/** A screen whose pages the mouse wheel turns. The later version has a second scroll wheel. */
public abstract class PagedScreen extends Screen
{
    protected PagedScreen(Component title)
    {
        super(title);
    }

    /** Upwards is positive. A touchpad sends many small parts of a notch. */
    public abstract void scrolled(double amount);

    @Override
    public final boolean mouseScrolled(double mouseX, double mouseY, double sideways, double amount)
    {
        if (super.mouseScrolled(mouseX, mouseY, sideways, amount))
            return true;
        scrolled(amount);
        return true;
    }
}
