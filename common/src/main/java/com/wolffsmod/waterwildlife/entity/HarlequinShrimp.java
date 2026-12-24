package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Harlequin shrimp, Harlekingarnele, crevette arlequin. Lives on nothing but starfish. */
public class HarlequinShrimp extends WildFish
{
    public HarlequinShrimp(EntityType<? extends HarlequinShrimp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HARLEQUIN_SHRIMP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.harlequin_shrimp.";
    }
}
