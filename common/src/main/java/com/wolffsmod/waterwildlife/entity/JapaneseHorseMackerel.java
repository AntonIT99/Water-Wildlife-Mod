package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Japanese horse mackerel, Japanische Bastardmakrele, chinchard du Japon. The shoal on which the large hunters off Japan live. */
public class JapaneseHorseMackerel extends WildFish
{
    public JapaneseHorseMackerel(EntityType<? extends JapaneseHorseMackerel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JAPANESE_HORSE_MACKEREL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.japanese_horse_mackerel.";
    }
}
