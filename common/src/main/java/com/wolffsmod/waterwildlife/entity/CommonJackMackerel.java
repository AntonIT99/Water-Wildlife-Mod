package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common jack mackerel, Australische Bastardmakrele, chinchard d'Australie. Large schools off Tasmania and southern Australia. */
public class CommonJackMackerel extends WildFish
{
    public CommonJackMackerel(EntityType<? extends CommonJackMackerel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_JACK_MACKEREL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_jack_mackerel.";
    }
}
