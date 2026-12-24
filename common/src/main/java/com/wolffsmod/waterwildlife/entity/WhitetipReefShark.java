package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Whitetip reef shark, Weißspitzen-Riffhai, requin corail. Slender, lies on the bottom by day. */
public class WhitetipReefShark extends WildFish
{
    public WhitetipReefShark(EntityType<? extends WhitetipReefShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHITETIP_REEF_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.whitetip_reef_shark.";
    }
}
