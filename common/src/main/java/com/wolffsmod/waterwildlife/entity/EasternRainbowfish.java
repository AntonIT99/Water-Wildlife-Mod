package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Eastern rainbowfish, Östlicher Regenbogenfisch, arc-en-ciel oriental. Iridescent shoals of tropical Queensland. */
public class EasternRainbowfish extends WildFish
{
    public EasternRainbowfish(EntityType<? extends EasternRainbowfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EASTERN_RAINBOWFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.eastern_rainbowfish.";
    }
}
