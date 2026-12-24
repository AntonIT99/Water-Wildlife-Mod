package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Kribensis, Purpurprachtbarsch, kribensis. A small cichlid that raises its young in caves. */
public class Kribensis extends WildFish
{
    public Kribensis(EntityType<? extends Kribensis> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KRIBENSIS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.kribensis.";
    }
}
