package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Triton's trumpet, Tritonshorn, trompette de Triton. Hunts starfish on coral reefs, the crown-of-thorns among them. */
public class TritonsTrumpet extends WildWalker
{
    public TritonsTrumpet(EntityType<? extends TritonsTrumpet> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TRITONS_TRUMPET;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tritons_trumpet.";
    }
}
