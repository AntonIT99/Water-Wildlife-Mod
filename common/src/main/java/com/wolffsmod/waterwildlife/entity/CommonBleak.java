package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common bleak, Ukelei, ablette. Glittering shoals under the surface of Europe's lakes and rivers. */
public class CommonBleak extends WildFish
{
    public CommonBleak(EntityType<? extends CommonBleak> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_BLEAK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_bleak.";
    }
}
