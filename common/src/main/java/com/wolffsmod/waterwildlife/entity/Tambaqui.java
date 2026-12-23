package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tambaqui, Schwarzer Pacu, tambaqui. The large, peaceful cousin of the piranhas. */
public class Tambaqui extends WildFish
{
    public Tambaqui(EntityType<? extends Tambaqui> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TAMBAQUI;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tambaqui.";
    }
}
