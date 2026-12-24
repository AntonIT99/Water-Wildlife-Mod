package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellow-lipped sea krait, Nattern-Plattschwanz, tricot rayé à lèvres jaunes. Hunts eels in the reef and rests on land. */
public class YellowLippedSeaKrait extends WildFish
{
    public YellowLippedSeaKrait(EntityType<? extends YellowLippedSeaKrait> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOW_LIPPED_SEA_KRAIT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellow_lipped_sea_krait.";
    }
}
