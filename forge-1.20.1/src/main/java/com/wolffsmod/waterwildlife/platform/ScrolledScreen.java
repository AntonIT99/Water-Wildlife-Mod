package com.wolffsmod.waterwildlife.platform;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.inventory.AbstractContainerScreen;
import net.minecraft.network.chat.Component;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.inventory.AbstractContainerMenu;

/** A window with slots and lists. The later version has a second scroll wheel and draws the darkness behind the window itself. */
public abstract class ScrolledScreen<T extends AbstractContainerMenu> extends AbstractContainerScreen<T>
{
    protected ScrolledScreen(T menu, Inventory inventory, Component title)
    {
        super(menu, inventory, title);
    }

    protected abstract boolean scrolled(double mouseX, double mouseY, double amount);

    @Override
    public final boolean mouseScrolled(double mouseX, double mouseY, double amount)
    {
        return scrolled(mouseX, mouseY, amount) || super.mouseScrolled(mouseX, mouseY, amount);
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
    {
        renderBackground(graphics);
        super.render(graphics, mouseX, mouseY, partialTick);
        renderTooltip(graphics, mouseX, mouseY);
    }
}
