package com.wolffsmod.waterwildlife.platform;

import com.google.common.collect.ImmutableMultimap;
import com.google.common.collect.Multimap;
import com.wolffsmod.waterwildlife.WaterWildlife;
import net.minecraftforge.common.ForgeMod;
import org.jetbrains.annotations.Nullable;

import net.minecraft.network.chat.Component;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResultHolder;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.ai.attributes.Attribute;
import net.minecraft.world.entity.ai.attributes.AttributeModifier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.Equipable;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.TooltipFlag;
import net.minecraft.world.level.Level;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.UUID;
import java.util.function.BiConsumer;

/** Something to wear that protects from nothing, but can change how fast its wearer is. */
public abstract class WornItem extends Item implements Equipable
{
    private final EquipmentSlot slot;
    private final double swimming;
    private final double walking;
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
        this.swimming = swimming;
        this.walking = walking;
        this.tooltip = tooltip;
    }

    /** Not from the start, because Forge registers its attributes after the items. */
    @Override
    public Multimap<Attribute, AttributeModifier> getDefaultAttributeModifiers(EquipmentSlot worn)
    {
        if (worn != this.slot)
            return super.getDefaultAttributeModifiers(worn);
        ImmutableMultimap.Builder<Attribute, AttributeModifier> modifiers = ImmutableMultimap.builder();
        if (this.swimming != 0.0)
            modifiers.put(ForgeMod.SWIM_SPEED.get(), change(this.swimming));
        if (this.walking != 0.0)
            modifiers.put(Attributes.MOVEMENT_SPEED, change(this.walking));
        return modifiers.build();
    }

    private AttributeModifier change(double share)
    {
        String name = WaterWildlife.id("worn." + this.slot.getName()).toString();
        return new AttributeModifier(UUID.nameUUIDFromBytes(name.getBytes(StandardCharsets.UTF_8)), name, share, AttributeModifier.Operation.MULTIPLY_BASE);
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
    public void appendHoverText(ItemStack stack, @Nullable Level level, List<Component> lines, TooltipFlag flag)
    {
        this.tooltip.accept(stack, lines);
        super.appendHoverText(stack, level, lines, flag);
    }
}
