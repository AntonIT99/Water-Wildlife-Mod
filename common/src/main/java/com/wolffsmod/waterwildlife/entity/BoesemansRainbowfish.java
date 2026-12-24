package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Boeseman's rainbowfish, Harlekin-Regenbogenfisch, arc-en-ciel de Boeseman. Blue in front, orange behind. */
public class BoesemansRainbowfish extends WildFish
{
    public BoesemansRainbowfish(EntityType<? extends BoesemansRainbowfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BOESEMANS_RAINBOWFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.boesemans_rainbowfish.";
    }
}
