package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Harlequin rasbora, Keilfleckbärbling, rasbora arlequin. Coppery shoals of the peat swamps. */
public class HarlequinRasbora extends WildFish
{
    public HarlequinRasbora(EntityType<? extends HarlequinRasbora> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HARLEQUIN_RASBORA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.harlequin_rasbora.";
    }
}
