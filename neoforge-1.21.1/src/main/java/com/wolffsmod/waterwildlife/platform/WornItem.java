package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import net.neoforged.neoforge.common.NeoForgeMod;

import net.minecraft.core.Holder;
import net.minecraft.network.chat.Component;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResultHolder;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.EquipmentSlotGroup;
import net.minecraft.world.entity.ai.attributes.Attribute;
import net.minecraft.world.entity.ai.attributes.AttributeModifier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.Equipable;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.TooltipFlag;
import net.minecraft.world.item.component.ItemAttributeModifiers;
import net.minecraft.world.level.Level;

import java.util.List;
import java.util.function.BiConsumer;

/** Something to wear that protects from nothing, but can change how fast its wearer is. */
public abstract class WornItem extends Item implements Equipable
{
    private final EquipmentSlot slot;
    private final ItemAttributeModifiers modifiers;
    private final BiConsumer<ItemStack, List<Component>> tooltip;

    /**
     * @param swimming
     *            what it adds to the speed in water, as a share of it
     * @param walking
     *            the same on land
     */
    protected WornItem(Properties properties, EquipmentSlot slot, double swimming, double walking, BiConsumer<ItemStack, List<Component>> tooltip)
    {
        super(properties);
        this.slot = slot;
        this.modifiers = change(change(ItemAttributeModifiers.EMPTY, NeoForgeMod.SWIM_SPEED, slot, swimming), Attributes.MOVEMENT_SPEED, slot, walking);
        this.tooltip = tooltip;
    }

    private static ItemAttributeModifiers change(ItemAttributeModifiers modifiers, Holder<Attribute> attribute, EquipmentSlot slot, double share)
    {
        if (share == 0.0)
            return modifiers;
        return modifiers.withModifierAdded(attribute, new AttributeModifier(WaterWildlife.id("worn." + slot.getName()), share, AttributeModifier.Operation.ADD_MULTIPLIED_BASE),
            EquipmentSlotGroup.bySlot(slot));
    }

    @Override
    public ItemAttributeModifiers getDefaultAttributeModifiers(ItemStack stack)
    {
        return this.modifiers;
    }

    @Override
    public EquipmentSlot getEquipmentSlot()
    {
        return this.slot;
    }

    @Override
    public InteractionResultHolder<ItemStack> use(Level level, Player player, InteractionHand hand)
    {
        return swapWithEquipmentSlot(this, level, player, hand);
    }

    @Override
    public void appendHoverText(ItemStack stack, TooltipContext context, List<Component> lines, TooltipFlag flag)
    {
        this.tooltip.accept(stack, lines);
        super.appendHoverText(stack, context, lines, flag);
    }
}
