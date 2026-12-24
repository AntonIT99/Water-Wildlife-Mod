package com.wolffsmod.waterwildlife.platform;

import org.jetbrains.annotations.Nullable;

import net.minecraft.network.chat.Component;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.TooltipFlag;
import net.minecraft.world.level.Level;

import java.util.List;
import java.util.function.BiConsumer;

/** An item that works for as long as its user holds the button. */
public abstract class SteadyItem extends Item
{
    /** In ticks. Nobody holds the button for an hour. */
    protected static final int DURATION = 72000;

    private final BiConsumer<ItemStack, List<Component>> tooltip;

    protected SteadyItem(Properties properties, BiConsumer<ItemStack, List<Component>> tooltip)
    {
        super(properties);
        this.tooltip = tooltip;
    }

    @Override
    public int getUseDuration(ItemStack stack)
    {
        return DURATION;
    }

    @Override
    public void appendHoverText(ItemStack stack, @Nullable Level level, List<Component> lines, TooltipFlag flag)
    {
        this.tooltip.accept(stack, lines);
        super.appendHoverText(stack, level, lines, flag);
    }
}
