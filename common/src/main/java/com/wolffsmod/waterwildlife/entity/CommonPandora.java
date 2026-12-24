package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common pandora, Rotbrasse, pageot commun. A slender pink seabream with blue dots. */
public class CommonPandora extends WildFish
{
    public CommonPandora(EntityType<? extends CommonPandora> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_PANDORA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_pandora.";
    }
}
