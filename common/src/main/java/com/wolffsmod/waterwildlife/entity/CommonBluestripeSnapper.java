package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common bluestripe snapper, Blaustreifen-Schnapper, vivaneau à raies bleues. */
public class CommonBluestripeSnapper extends WildFish
{
    public CommonBluestripeSnapper(EntityType<? extends CommonBluestripeSnapper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_BLUESTRIPE_SNAPPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_bluestripe_snapper.";
    }
}
