package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tompot blenny, Gestreifter Schleimfisch, blennie gattorugine. The large blenny with a feathery tentacle over each eye. */
public class TompotBlenny extends WildFish
{
    public TompotBlenny(EntityType<? extends TompotBlenny> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TOMPOT_BLENNY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tompot_blenny.";
    }
}
